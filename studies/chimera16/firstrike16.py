"""Competing directed damage links with a no-event option, development folds only."""

import sys

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index

I, J = np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5)


def angles(x):
    delta = x[:, None, :, :3] - x[:, :, None, :3]
    distance = np.linalg.norm(delta, axis=-1)
    y, p = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    direction = np.stack([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)], -1)
    dot = (delta * direction[:, :, None]).sum(-1) / distance.clip(min=1)
    return distance, np.exp(30 * (dot.clip(-1, 1) - 1))


def design(h):
    x = h[:, -1]
    live = x[..., 5] > 0
    valid = live[:, I] & live[:, J]
    dist, a = angles(x)
    _, old = angles(h[:, -2])
    s = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1]
    near = np.exp(-dist[:, I, J] / 1000)
    fields = [
        np.ones_like(near),
        near,
        near**2,
        s[:, I, J],
        s[:, J, I],
        x[:, I, 5] / 100,
        x[:, J, 5] / 100,
        x[:, I, 7] / 5000,
        x[:, J, 7] / 5000,
        x[:, I, 13],
    ]
    base = np.stack(fields, -1).astype(np.float32)
    idx = peer_index(live)
    row = np.arange(len(x))[:, None]

    def features(i, j):
        out = a[row, i, j]
        rev = a[row, j, i]
        return np.stack([out, rev, out * rev, near * out, old[row, i, j], old[row, j, i]], -1)

    direct = features(I, J)
    rotated = features(idx[:, I], idx[:, J])
    side = np.arange(10) // 5
    aim = a * (live[:, :, None] & live[:, None, :] & (side[:, None] != side))
    help_aim = (aim.sum(1)[:, J] - aim[:, I, J]).clip(0, 1)
    threat = (aim.sum(1)[:, I] - aim[:, J, I]).clip(0, 1)
    social = np.stack([help_aim, threat, help_aim * direct[..., 0], threat * direct[..., 1]], -1)
    return valid, dict(
        context=base,
        direct=np.concatenate([base, direct], -1),
        rotated=np.concatenate([base, rotated], -1),
        social=np.concatenate([base, direct, social], -1),
    )


def labels(valid, horizon=64):
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:, I, J]
    t = np.where(valid & (damage > 0) & (damage <= horizon), damage, 999)
    first = t.min(1, keepdims=True)
    y = np.concatenate([(t == first) & (first <= horizon), first == 999], 1)
    return (y / y.sum(1, keepdims=True)).astype(np.float32)


def fit(x, valid, y, tr, te):
    z = x[tr]
    mask = valid[tr]
    target = y[tr]
    beta = torch.zeros(x.shape[-1], device=x.device)
    beta[0] = -5
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=65, line_search_fn="strong_wolfe")

    def logits(z, mask):
        return torch.nn.functional.pad((z @ beta).masked_fill(~mask, -100), (0, 1))

    def closure():
        opt.zero_grad()
        loss = -(target * logits(z, mask).log_softmax(1)).sum() / len(tr) + 0.00005 * beta[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], valid[te]).softmax(1).cpu().numpy()


def main(builder=design, profile="firstrike", horizon=64):
    test = "--test" in sys.argv
    device = "cpu" if test else "cuda"
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, recipes = builder(h)
    y = labels(valid, horizon)
    for maps in (False, True):
        split = "maps" if maps else "teams"
        result = {}
        for k, v in recipes.items():
            x = torch.as_tensor(v, device=device, dtype=torch.float32)
            p = np.full((n, 51), np.nan)
            for _, _, tr, te in folds(d, maps):
                tr, te = tr.copy(), te.copy()
                if test:
                    tr = tr[:800]
                p[te] = fit(x, torch.as_tensor(valid, device=device), torch.as_tensor(y, device=device), tr, te)
                np.testing.assert_allclose(p[te].sum(1), 1, atol=1e-6)
                if test:
                    break
            if not test:
                assert np.isfinite(p).all()
                result[k] = p
            print(split, k, np.nanmean(((p - y[:n]) ** 2).sum(1)), flush=True)
        if not test:
            np.savez(OUT / f"{profile}-{split}-local.npz", **result)


if __name__ == "__main__":
    main()

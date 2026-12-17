"""Forecast damage from multiple live opponents with synchronized approach histories."""

import sys

import numpy as np
import torch
from firstrike16 import angles
from history16 import DEST, OUT, development, folds, load_forecasts
from social16 import peer_index


def eligible(h):
    live = h[:, -1, :, 5] > 0
    opp = live.reshape(-1, 2, 5).sum(2)[:, ::-1].repeat(5, 1)
    return np.where(live & (opp >= 2))


def batch(h, links, hits, r, t):
    j = (1 - t[:, None] // 5) * 5 + np.arange(5)
    row = np.arange(len(t))
    x = h[r, -1]
    live = x[row[:, None], j, 5] > 0
    dist, aim = angles(x)
    near = np.exp(-dist[row[:, None], j, t[:, None]] / 1000) * live
    facing = aim[row[:, None], j, t[:, None]] * live
    rev = aim[row[:, None], t[:, None], j] * live
    pos = h[r, -6:, :, :2]
    a = pos[row[:, None], :, j]
    origin = pos[row, :, t][:, None]
    delta = origin[:, :, 1:] - a[:, :, 1:]
    unit = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1)
    motion = np.diff(a, axis=2) / 120
    radial = (unit * motion).sum(3).clip(0, 1) * live[..., None]
    lateral = (unit[..., 0] * motion[..., 1] - unit[..., 1] * motion[..., 0]).clip(-1, 1) * live[..., None]
    i, k = np.triu_indices(5, 1)
    weight = near[:, i] * near[:, k]
    spread = 1 - (unit[:, i, -1] * unit[:, k, -1]).sum(2)
    fields = [
        x[row, t, 5] / 100,
        x[row, t, 6] / 100,
        x[row, t, 13],
        t // 5,
        live.sum(1) / 5,
        (weight * spread).max(1),
        np.linalg.norm(np.diff(origin[:, 0], axis=1), axis=-1).mean(1) / 120,
    ]
    for f in (
        near,
        facing,
        rev,
        near * facing,
        links[r[:, None], j, t[:, None]],
        links[r[:, None], t[:, None], j],
        hits[r[:, None], j, t[:, None]],
        hits[r[:, None], t[:, None], j],
        np.linalg.norm(motion, axis=-1).mean(2),
        radial.mean(2),
        abs(lateral).mean(2),
    ):
        z = np.sort(f * live, axis=1)
        fields.extend([z[:, -1], z[:, -2], z.mean(1)])
    base = np.column_stack(fields).astype(np.float32)
    idx = peer_index(np.pad(live, ((0, 0), (0, 5))))[:, :5]
    shuffled = np.take_along_axis(lateral, idx[..., None], axis=1)
    np.testing.assert_array_equal(np.sort(shuffled, 1), np.sort(lateral, 1))

    def pair(lat, offset):
        def side(u, v):
            s = slice(0, 4) if offset else slice(1, 5)
            together = np.minimum(radial[:, u, 1:], radial[:, v, s])
            product = lat[:, u, 1:] * lat[:, v, s]
            return np.stack([together, together * product.clip(min=0), together * (-product).clip(min=0)], -1)

        f = (side(i, k) + side(k, i)) / 2
        return np.column_stack([base, f.max((1, 2)), (f * weight[..., None, None]).max((1, 2))])

    return dict(base=base, sync=pair(lateral, False), rotated=pair(shuffled, False), lag=pair(lateral, True))


def fit(x, y, tr, te):
    z = x[tr]
    target = y[tr]
    beta = torch.zeros(x.shape[1] + 1, device=x.device)
    beta[0] = -5
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=100, line_search_fn="strong_wolfe", tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ beta[1:] + beta[0], target, reduction="sum")
        loss = (loss + beta[1:].square().sum()) / len(tr)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (x[te] @ beta[1:] + beta[0]).sigmoid().cpu().numpy()


def target(h, r, t):
    delay = np.load(OUT / "outcomes-local.npz")["damage"][r, :, t]
    return (((delay > 0) & (delay <= 128) & (h[r, -1, :, 5] > 0)).sum(1) >= 2).astype(float)


def main(select=eligible, build=batch, label=target, profile="sync"):
    test = "--test" in sys.argv
    device = "cpu" if test else "cuda"
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, t = select(h)
    links = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1]
    hits = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    bins = {}
    for s in range(0, 12000 if test else len(r), 4000):
        for name, z in build(h, links, hits, r[s : s + 4000], t[s : s + 4000]).items():
            bins.setdefault(name, []).append(z)
    y = torch.as_tensor(label(h, r, t), device=device, dtype=torch.float32)
    for split in ("teams", "maps"):
        pred = {}
        for key, blocks in bins.items():
            x = torch.as_tensor(np.concatenate(blocks), device=device, dtype=torch.float32)
            p = np.full((r < n).sum(), np.nan)
            for _, _, train, evalrows in folds(d, split == "maps"):
                tr = np.flatnonzero(np.isin(r, train))
                te = np.flatnonzero(np.isin(r, evalrows))
                if test:
                    tr, te = np.arange(10000), np.arange(10000, 12000)
                p[te] = fit(x, y, tr, te)
                if test:
                    break
            assert np.isfinite(p[te] if test else p).all()
            pred[key] = p
            print(split, key, flush=True)
        if not test:
            np.savez(OUT / f"{profile}-{split}-local.npz", **pred)
        else:
            break


if __name__ == "__main__":
    main()

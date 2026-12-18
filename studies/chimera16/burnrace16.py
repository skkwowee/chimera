"""Forecast which opposing pair first exchanges HE or fire damage. Include dead throwers."""

import numpy as np
import torch
from competition16 import degrees
from firstrike16 import I, J
from history16 import DEST, OUT, development, folds, load_forecasts
from social16 import peer_index


def targets(kind):
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, I, J, kind]
    t = np.where((t > 0) & (t <= 128), t, 999)
    best = t.min(1, keepdims=True)
    label = np.c_[(t == best) & (t < 999), best == 999]
    return (label / label.sum(1, keepdims=True)).astype("f")


def features(h, kind):
    s = h[:, -1]
    live = s[:, :, 5] > 0
    near = np.exp(-np.linalg.norm(s[:, I, :3] - s[:, J, :3], axis=2) / 800)
    aim = np.exp(-degrees(s)[:, I, J] / 25)
    item = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1, :, 0]
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -2:].any(1)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :, 3:6]
    held = inv[..., 0] if kind == 1 else inv[..., 1:].sum(3)
    loss = (held[:, 1:] < held[:, :-1]) & (h[:, -4:, :, 5] > 0)
    events = np.load(OUT / "burnstate-local.npy")
    age = events[:, :, kind - 1]
    agebin = np.stack([(age > k) & (age <= k + 32) for k in range(0, 192, 32)], axis=2)
    current = events[:, :, 2] > 0
    r = np.arange(len(h))[:, None]
    base = np.dstack(
        [
            np.ones_like(near),
            live[:, I],
            near,
            aim,
            s[:, I, 13],
            s[:, I, 7] / 5000,
            s[:, J, 5] / 100,
            s[:, J, 6] / 100,
            item[:, I] == 2,
            held[:, -1, I],
            damage[:, I, J],
            damage[:, J, I],
            loss[:, :, I].transpose(0, 2, 1),
        ]
    )

    def clock(i):
        z = agebin[r, i]
        return np.dstack([z, z * near[..., None], current[r, i]])

    def geometry(j):
        v = s[r, j, :3] - events[:, I, 3:]
        dist = np.linalg.norm(v, axis=2)
        step = s[r, j, :3] - h[r, -2, j, :3]
        future = np.linalg.norm(v + step, axis=2)
        return (
            np.dstack([np.exp(-dist / 160), dist < 175, dist < 300, np.exp(-future / 160), abs(v[:, :, 2]) < 90])
            * current[:, I, None]
        )

    # Permute the whole team including dead actors, retaining its event counts.
    peer = I // 5 * 5 + (I + 1) % 5
    victim = peer_index(live)[:, J]
    fields = dict(base=base, clock=clock(I), wrong=clock(peer), geometry=geometry(J), swap=geometry(victim))
    models = dict(base=[], time=["clock"], sender=["wrong"])
    if kind == 2:
        models.update(origin=["clock", "geometry"], receiver=["clock", "swap"])
    mask = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in names) for k, v in fields.items()])
            for names in models.values()
        ]
    )
    return live[:, J], np.dstack(list(fields.values())).astype("f"), list(models), mask.astype("f")


def train(x, live, y, mask, tr, te):
    z = x[tr]
    ok = live[tr]
    target = y[tr, None, :]
    beta = torch.zeros_like(mask)
    beta[:, 0] = -7
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=90, line_search_fn="strong_wolfe")

    def logits(a, b):
        v = (a @ (beta * mask).T).transpose(1, 2)
        return torch.nn.functional.pad(v.masked_fill(~b[:, None, :], -100), (0, 1))

    def closure():
        opt.zero_grad()
        loss = -(logits(z, ok).log_softmax(2) * target).sum() / len(tr) + 0.00001 * beta[:, 1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], live[te]).softmax(2).cpu().numpy()


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    for kind in (1, 2):
        valid, x, keys, mask = features(h, kind)
        y = targets(kind)
        assert not y[:, :50][~valid].any()
        a, b, c, m = [torch.as_tensor(z, device="cuda") for z in (x, valid, y, mask)]
        for split in ("maps", "teams"):
            out = np.full((n, len(keys), 51), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if len(te):
                    out[te] = train(a, b, c, m, tr.copy(), te.copy())
            np.testing.assert_allclose(out.sum(2), 1, atol=1e-6)
            np.savez(OUT / f"burnrace{kind}-{split}-local.npz", **{k: out[:, l] for l, k in enumerate(keys)})
            print(kind, split, flush=True)


if __name__ == "__main__":
    main()

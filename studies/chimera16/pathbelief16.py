"""Weight projected paths from historical movements inside each training fold."""

import numpy as np
import pandas as pd
import torch
from history16 import OUT, development, folds, load_forecasts
from holdlead16 import build
from mutual16 import I, J, targets, train
from social16 import peer_index


def history(h):
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    shot = np.load(OUT / "fireclock-local.npz")["counts"]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    step = np.load(OUT / "demosound-local.npz")["events"]
    side = np.arange(10) // 5
    rival = side[:, None] != side

    def key(t):
        s = h[:, t]
        move = s[:, :, :2] - h[:, t - 1, :, :2]
        dist = np.linalg.norm(move, axis=2)
        speed = np.digitize(dist, [20, 55, 90])
        now = 16 + 4 * (t + 1)
        v = (fine[:, now, :, :2] - fine[:, now - 1, :, :2]) * 4
        along = (v * move).sum(2) / dist.clip(min=1)
        cross = v[:, :, 1] * move[:, :, 0] - v[:, :, 0] * move[:, :, 1]
        mode = np.select([along < dist * 0.5, cross > dist * 30, cross < -dist * 30], [1, 2, 3], default=0)
        e = step[:, t, :, 1]
        frac = e[:, None, :, 1:2] / 32
        loc = s[:, :, None, :3] * (1 - frac) + h[:, t - 1, :, None, :3] * frac
        reach = (e[:, None, :, 0] > 0) & (np.linalg.norm(loc - e[:, None, :, 3:], axis=3) <= e[:, None, :, 2])
        hidden = (reach & rival & ~view[:, t]).any(2)
        combat = (shot[:, t] > 0).astype(int) + 2 * (view[:, t] & rival).any(2) + 4 * hidden
        return (speed * 4 + mode) * 8 + combat, move

    old, v = key(-2)
    current, u = key(-1)
    v *= np.minimum(1, 125 / np.linalg.norm(v, axis=2).clip(min=1))[:, :, None]
    perp = v[:, :, [1, 0]] * [-1, 1]
    options = np.stack([v * 0, v, (v + perp) / np.sqrt(2), (v - perp) / np.sqrt(2)], 2)
    choice = np.linalg.norm(options - u[:, :, None], axis=3).argmin(2)
    use = (h[:, -1, :, 5] > 0) & (fine[:, 11, :, 5] > 0) & (np.linalg.norm(v, axis=2) > 10)
    return old, current, choice, use


def estimate(old, choice, use, tr, full):
    scale = 1 if full else 8
    freq = np.bincount((old[tr][use[tr]] // scale) * 4 + choice[tr][use[tr]], minlength=512 // scale).reshape(-1, 4)
    return np.repeat((freq + 2) / (freq.sum(1, keepdims=True) + 8), scale, axis=0)


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    old, current, choice, use = history(h)
    valid, raw, names, mask = build(h)
    base = raw[:, :, mask[names.index("forward")].astype(bool)]
    del raw

    def gpu(x):
        return torch.as_tensor(x, device="cuda")

    grid = gpu(np.load(OUT / "pathgrid-local.npy")[:, :, 0]).float()
    live = gpu(valid)
    y = gpu(targets())
    peer = gpu(peer_index(h[:, -1, :, 5] > 0))
    row = gpu(np.arange(len(d))[:, None])
    key = gpu(current)
    i, j = gpu(I), gpu(J)
    keys = ["forward", "straight", "uniform", "kinematic", "context", "swap"]
    offset = base.shape[2]
    width = 6
    x = torch.zeros((len(h), 50, offset + width * 5), device="cuda")
    x[:, :, :offset] = gpu(base)
    del base
    masks = torch.zeros((6, x.shape[2]), device="cuda")
    masks[:, :offset] = 1

    def put(idx, z):
        start = offset + (idx - 1) * width
        x[:, :, start : start + width] = torch.cat([z, z * (1 - z)], 2)
        masks[idx, start : start + width] = 1

    put(1, grid[:, :, :, 1, 1])
    put(2, grid.mean((3, 4)))

    def mix(p):
        w = p[:, i, :, None] * p[:, j, None, :]
        return (grid.flatten(3) @ w.reshape(len(h), 50, 16, 1)).squeeze(3)

    rows = []
    for split in ("teams", "maps"):
        out = np.full((n, len(keys), 10, 11), np.nan, dtype="f")
        audit = np.zeros((n, 10, 2, 4))
        for fold, name, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            for k in (0, 1):
                w = estimate(old, choice, use, tr, k)
                audit[te, :, k] = w[old[te]]
                p = gpu(w.astype("f"))[key]
                put(3 + k, mix(p))
            put(5, mix(p[row, peer]))
            out[te] = train(x, live, y, masks, tr.copy(), te.copy())
            print(split, fold, name, flush=True)
        np.testing.assert_allclose(out.sum(3), 1, atol=1e-6)
        np.savez(OUT / f"pathbelief-{split}-local.npz", **{k: out[:, idx] for idx, k in enumerate(keys)})
        for k in (0, 1):
            p = audit[:, :, k][use[:n]]
            target = choice[:n][use[:n]]
            rows.append(
                dict(
                    split=split,
                    model=keys[3 + k],
                    players=len(p),
                    brier=((p - np.eye(4)[target]) ** 2).sum(1).mean(),
                    accuracy=(p.argmax(1) == target).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "pathchoice.csv", index=False)


if __name__ == "__main__":
    main()

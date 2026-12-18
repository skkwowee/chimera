"""Forecast credited replies to each candidate first kill, including no reply."""

import numpy as np
import pandas as pd
import torch
from competition16 import degrees
from fallpair16 import labels
from firstrike16 import I, J, fit
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights

C = J[:, None] // 5 * 5 + (J[:, None] + np.arange(1, 5)) % 5


def build(h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    valid = live[:, I] & live[:, J]
    ok = valid[..., None] & live[:, C]
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    aim = np.exp(-degrees(x) / 10)
    k = I[:, None]
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=-1) / 125

    def near(a, b):
        return np.exp(-np.linalg.norm(x[:, a, :3] - x[:, b, :3], axis=-1) / 600)

    path = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    rays = path.mean((-1, -2), dtype=np.float32)
    e = C * 5 + k % 5
    base = np.stack(
        np.broadcast_arrays(
            np.ones_like(ok),
            x[:, k, 5] / 100,
            x[:, C, 5] / 100,
            x[:, C, 7] / 5000,
            near(C, k),
            near(C, J[:, None]),
            aim[:, C, k],
            aim[:, k, C],
            seen[:, -1, C, k],
            seen[:, -2, C, k],
            seen[:, -1, k, C],
            speed[:, C],
            speed[:, k],
            path[:, e, 0, 0, 0, 0],
        ),
        -1,
    ).astype("f")
    proj = rays[:, e, 0]
    mean = (proj * ok[..., None]).sum(2, keepdims=True) / ok.sum(2, keepdims=True)[..., None].clip(min=1)
    perm = np.broadcast_to(np.arange(4, dtype="i1"), ok.shape).copy()
    for offset in range(3, 0, -1):
        other = (np.arange(4, dtype="i1") + offset) % 4
        perm = np.where(ok & ok[:, :, other], other, perm)
    rotate = np.take_along_axis(proj, perm[..., None], 2)
    np.testing.assert_allclose((rotate * ok[..., None]).sum(2), (proj * ok[..., None]).sum(2))
    return (
        valid,
        ok,
        base,
        dict(
            rotate=rotate,
            attacker=path[:, :, 0, :, 0, :].mean(-1, dtype=np.float32)[:, e],
            helper=path[:, :, 0, :, :, 0].mean(-1, dtype=np.float32)[:, e],
            state=None,
            forward=proj,
            reverse=rays[:, e, 1],
            pool=np.broadcast_to(mean, proj.shape),
        ),
    )


def truth(valid, ok):
    data = np.load(OUT / "outcomes-local.npz")
    ticks = np.where(data["when"] > 0, data["when"], 999)
    r, e = np.where(labels(valid))
    a, b = I[e], J[e]
    t = ticks[r, a]
    gap = t - ticks[r, b]
    resp = data["who"][r, a]
    hit = (
        (C[e] == resp[:, None])
        & ok[r, e]
        & (ticks[r[:, None], C[e]] >= t[:, None])
        & (gap[:, None] > 0)
        & (gap[:, None] <= 128)
    )
    y = np.zeros((*valid.shape, 5), dtype="f")
    y[r, e] = np.column_stack([hit, ~hit.any(1)])
    assert (y[r, e].sum(1) == 1).all()
    return r, e, y


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    valid, ok, base, modes = build(h)
    r, e, y = truth(valid, ok)
    idx = r * 50 + e
    mask = torch.as_tensor(ok.reshape(-1, 4), device="cuda")
    target = torch.as_tensor(y.reshape(-1, 5), device="cuda")
    rows = []
    w = weights(dev)
    for split in ("maps", "teams"):
        joint = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"].reshape(n, 50)
        pred = {}
        for name, extra in modes.items():
            z = base if extra is None else np.concatenate([base, extra.astype("f")], -1)
            x = torch.as_tensor(z.reshape(-1, 4, z.shape[-1]), device="cuda")
            p = np.full((n, 50, 4), np.nan, dtype="f")
            for _, _, tr, te in folds(d, split == "maps"):
                train = idx[np.isin(r, tr)]
                test = (te[:, None] * 50 + np.arange(50)).ravel()
                p[te] = fit(x, mask, target, train, test)[:, :4].reshape(-1, 50, 4)
            assert np.isfinite(p).all() and p[~ok[:n]].max() < 1e-8
            pred[name] = p
            print(split, name, flush=True)
            del x
        np.savez(OUT / f"pathtrade-{split}-local.npz", **pred)
        a, b = r[r < n], e[r < n]
        observed = y[:n, :, :4]
        for task in ("choice", "trade", "prospective", "triple"):
            use = task in ("choice", "trade")
            frame = dev.iloc[a] if use else dev
            wt = weights(frame) if use else w
            truth_mass = observed[a, b] if use else observed.reshape(n, -1)
            losses = {}
            for name, p in pred.items():
                mass = p[a, b] if use else (joint[:, :, None] * p).reshape(n, -1)
                diff = mass - truth_mass
                losses[name] = diff.sum(1) ** 2 + ((diff**2).sum(1) if task in ("choice", "triple") else 0)
            for key in modes:
                if key == "forward":
                    continue
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        events=int(truth_mass.sum()),
                        windows=len(frame),
                        brier=wt @ losses["forward"],
                        reference=wt @ losses[key],
                        **interval(frame, wt, losses[key] - losses["forward"]),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "pathtrade.csv", index=False)


if __name__ == "__main__":
    main()

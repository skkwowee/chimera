"""One-second gun damage risk from own history, ally layout and map alone."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights


def inputs(d, h, r, j, mask_missing=True):
    x = h[r, -1, j]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    other = h[r[:, None], -1, mates]
    live = other[:, :, 5] > 0
    dist = np.linalg.norm(other[:, :, :3] - x[:, None, :3], axis=2)
    nearest = np.where(live, dist, 3000).min(1).clip(max=3000)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -9:, j]
    speed = np.linalg.norm(np.diff(pose[:, :, :2], axis=1), axis=2)
    yaw = np.abs((np.diff(pose[:, :, 3], axis=1) + 180) % 360 - 180)
    if mask_missing:
        missing = (pose[:, :, 5] <= 0).any(1)
        speed[missing] = 0
        yaw[missing] = 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    loss = h[r, -3:-1, j, 5] - x[:, 5, None]
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    return np.c_[
        j >= 5,
        d.seconds.to_numpy()[r],
        x[:, [5, 6, 7, 11, 13]],
        live.sum(1),
        nearest,
        np.exp(-nearest / 500),
        loss,
        loss > 0,
        fire,
        fire > 0,
        ready,
        speed[:, -1],
        speed.mean(1),
        speed.std(1),
        yaw[:, -1],
        yaw.mean(1),
    ]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z = np.load(OUT / "mapopen-local.npz")
    r, j, x = z["r"], z["j"], z["x"]
    np.testing.assert_array_equal((r, j), np.where(h[:, -1, :, 5] > 0))
    base = inputs(d, h, r, j)
    static = np.c_[base, x[:, :4]]
    variants = dict(base=base, static=static, forward=np.c_[static, x[:, 4:11]], reverse=np.c_[static, x[:, 11:]])
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 0) & (t <= 64)
    count = (r < n).sum()
    frame = d.iloc[r[:count]].reset_index(drop=True)
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(count, np.nan) for key in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, v in variants.items():
                pred[key][b] = fit(v, y, a, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"maprisk-{split}-local.npz", r=r[:count], j=j[:count], **pred)
        target = y[:count]
        for key, ctrl in [("static", "base"), ("forward", "static"), ("forward", "reverse"), ("forward", "base")]:
            p, q = pred[key], pred[ctrl]
            loss = (target - p) ** 2
            calls = p >= 0.2
            hits = calls & target
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    n=count,
                    events=target.sum(),
                    rate=w @ target,
                    mean=w @ p,
                    brier=w @ loss,
                    calls=calls.sum(),
                    false=(calls & ~target).sum(),
                    lead=np.median(t[:count][hits]) / 64,
                    **interval(frame, w, (target - q) ** 2 - loss),
                )
            )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "maprisk.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()

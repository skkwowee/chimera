"""Outer-fold logistic baseline for delayed off-angle exposures.
Use only sampled geometry at and before the landmark."""

import numpy as np
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclaseopalscore16 import load
from crocoiteeuclasespinelnet16 import ANGLE, OUT, SPLITS
from crocoitefeednet16 import degrees

FILE = OUT / "crocoiteeuclasespinelproxy-local.npz"


def geometry(b, z):
    s = b["s"]
    n, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k

    def snapshot(h):
        x = z["x"][s, h + 1]
        angle = degrees(x)
        line = z["view"][s, h] & (x[:, :, 14, None] <= 0)
        aim = (angle <= 25) & line & b["alive"][:, :, None]
        cover = (aim & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)).any(1)
        distance = np.linalg.norm(x[n, i, :3] - x[n, j, :3], axis=1)
        off = angle[n, i, j]
        facing = angle[n, j, i]
        clear = line[n, j, i]
        exposed = clear & (facing < 25) & (off > 45) & ~cover[n, j]
        return np.c_[
            clear,
            off > 45,
            facing < 25,
            cover[n, j],
            line[n, i, j],
            np.log1p(distance),
            np.exp(-distance / 450),
            np.exp(-facing / 20),
            np.exp(-off / 20),
            np.tanh((off - 45) / 20),
            np.tanh((25 - facing) / 20),
            clear * np.exp(-facing / 20),
            exposed,
            x[n, i, 14] > 0,
            x[n, j, 14] > 0,
            z["veil"][s[n], h, j, i],
        ]

    now = snapshot(3)
    prev = snapshot(1)
    return n, i, k, now, prev


def main():
    b, z, *_ = load()
    n, i, k, now, prev = geometry(b, z)
    with np.load(ANGLE) as f:
        y = f["delayed"][n, i, k]
    assert not (now[:, 12].astype(bool) & y).any()
    out = {"now": now, "n": n, "i": i, "k": k}
    for split in SPLITS:
        key = split + "_"
        for mode, raw in [("pose", now), ("motion", np.c_[now, now - prev])]:
            pred = np.full(len(n), np.nan)
            for train, test in zip(b[key + "tr"], b[key + "te"], strict=True):
                tr, te = train[n] & (now[:, 12] == 0), test[n]
                xx, st = m.transform(raw, tr)
                beta = m.logistic(xx, y[tr], penalty=15)
                pred[te] = m.expit(st(raw[te]) @ beta)
            assert np.isfinite(pred).all()
            p = np.zeros(b["mask"].shape)
            p[n, i, k] = np.where(now[:, 12] > 0, 0, pred)
            out[key + mode] = p
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()

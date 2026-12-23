"""Paired displacement scores on occlusion episodes, with position
error conditional on target survival and the round still being live."""

import numpy as np
import pandas as pd
from crocoiteaxinitecast16 import FILE as CAST
from crocoiteaxinitegrid16 import POINTS
from crocoiteaxinitenet16 import FILE, GRID, development, rotate, sample
from crocoitebondscore16 import OUT, score, units


def norm(p):
    return p / p.sum(1, keepdims=True).clip(1e-12)


def plans(a, b, c, split, t):
    ix = a["index"]
    key = split + "_"
    pp = {mode: b[key + mode + str(t)].astype(float) for mode in ("full", "local", "motion", "bare", "mirror")}
    for p in pp.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    # Negative evidence at +8 relative to the last glimpse, independent of the scoring horizon.
    seen = c["seen"][:, 1, :25]
    for name, alpha in (("soft", 0.4), ("hard", 0.03)):
        p = pp["local"].copy()
        p[:, :25] = norm(p[:, :25] * np.where(seen, alpha, 1)) * (1 - p[:, 25:])
        pp[name] = p
    speed = rotate(a["speed"][ix], -a["yaw"][ix])
    return pp, speed


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(GRID) as a, np.load(FILE) as b, np.load(CAST) as c:
        ix = a["index"]
        np.testing.assert_array_equal(ix, b["index"])
        np.testing.assert_array_equal(ix, c["ix"])
        q = c["q"]
        meta = dict(r=z["r"][a["s"]])
        masks = dict(all=q >= 0, double=a["double"], wall=a["wall"], clean=a["double"] & a["wall"])
        for split in ("strict", "teams", "maps"):
            for t in (32, 64):
                pp, speed = plans(a, b, c, split, t)
                y = a["label" + str(t)][ix]
                truth = np.eye(26)[y]

                def loss(p, truth=truth):
                    return np.c_[
                        ((p - truth) ** 2).sum(1),
                        -(truth * np.log(p.clip(1e-12))).sum(1),
                        (p[:, 25] - truth[:, 25]) ** 2,
                    ]

                score(
                    rows,
                    d,
                    units(meta, q, masks),
                    split,
                    "route" + str(t),
                    {k: loss(p) for k, p in pp.items()},
                    ["joint", "nll", "gone"],
                    "local",
                )
                groups = units(meta, q, {k: v & (y < 25) for k, v in masks.items()})
                dest = a["pos" + str(t)][ix]
                points = POINTS * t / 64
                mean = {k: norm(p[:, :25]) @ points for k, p in pp.items()}
                mean.update(frozen=0 * speed, linear=speed * t / 64, half=speed * t / 128, quarter=speed * t / 256)

                def err(v, dest=dest):
                    r = np.linalg.norm(v - dest, axis=1)
                    return np.c_[r, r * r, r > 64, r > 128]

                score(
                    rows,
                    d,
                    groups,
                    split,
                    "position" + str(t),
                    {k: err(p) for k, p in mean.items()},
                    ["distance", "squared", "outside64", "outside128"],
                    "local",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxinitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

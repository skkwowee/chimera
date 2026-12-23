"""Orientation controls and a training-only least squares motion
baseline. Conditional position scores omit death or round end."""

import numpy as np
import pandas as pd
from crocoiteaxiniteangle16 import FILE, GRID, development, g, sample
from crocoiteaxinitegrid16 import POINTS, rotate
from crocoitebondscore16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(GRID) as a, np.load(FILE) as b:
        ix = b["ix"]
        s = a["s"][a["q"]]
        q = a["q"][ix]
        pos = a["pos64"][ix]
        y = a["label64"][ix]
        speed = rotate(a["speed"][ix], -a["yaw"][ix])
        groups = units(
            dict(r=z["r"][a["s"]]),
            q,
            dict(all=y < 25, double=(y < 25) & a["double"], wall=(y < 25) & a["double"] & a["wall"]),
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {k[len(key) :]: b[k][:, :25].astype(float) for k in b.files if k.startswith(key)}
            out = {k: (p @ POINTS) / p.sum(1, keepdims=True) for k, p in pp.items()}
            out["fit"] = np.zeros_like(speed)
            for train, test in zip(tr[:, s[ix]], te[:, s[ix]], strict=True):
                keep = train & (y < 25) & a["double"]
                beta = (pos[keep] * speed[keep]).sum() / (speed[keep] ** 2).sum()
                out["fit"][test] = speed[test] * beta

            def err(v, pos=pos):
                r = np.linalg.norm(v - pos, axis=1)
                return np.c_[r, r * r, r > 64]

            score(
                rows,
                d,
                groups,
                split,
                "motion",
                {k: err(v) for k, v in out.items()},
                ["distance", "square", "miss"],
                "local",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxinitebearing.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

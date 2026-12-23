"""Stress-test scaling and assess calibration on chronological round openings."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadescale16 import OUT, PRED, SPLITS, expit, load, logit, losses, score, shift
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    opening = first(r, t, r >= 0, t)
    mask = np.zeros(len(t), bool)
    mask[opening] = True
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    groups = units(
        dict(r=ids),
        r,
        dict(all=r >= 0, opening=mask, later=~mask, even=size[:, 0] == size[:, 1], uneven=size[:, 0] != size[:, 1]),
    )
    rows = []
    cal = []
    with np.load(PRED) as f, np.load(OUT / "crocoiteeuclasejadeproxy-local.npz") as g:
        for split in SPLITS:
            k = split + "_"
            base = f[k + "base"]
            bare = f[k + "bare"]
            agate = f[k + "agate"]
            scaled = shift(base, agate, base, 4)
            vals = dict(
                base=base,
                bare=bare,
                agate=agate,
                scaled=scaled,
                half=shift(base, agate, base, 2),
                swapped=shift(base, g[k + "swap"], base, 4),
                wrong=shift(base, g[k + "wrong"], base, 4),
            )
            for v in (0.85, 0.95, 1.05, 1.15):
                vals["temp" + str(v)] = expit(logit(base) * v)
                vals["count" + str(v)] = shift(bare, base, bare, v)
            for key in ("sharp", "distance", "exposure"):
                for scale in (3, 4, 5, 6, 7, 9):
                    vals[key + str(scale)] = shift(base, g[k + key], base, scale)
            for name, p in vals.items():
                if name not in ("base", "agate", "scaled", "sharp4"):
                    continue
                for use in ("opening", "all"):
                    ix = opening if use == "opening" else np.arange(len(t))
                    for j in range(10):
                        u = ix[np.minimum((10 * p[ix]).astype(int), 9) == j]
                        if len(u):
                            cal.append(
                                dict(
                                    split=split,
                                    design=name,
                                    scope=use,
                                    bin=j,
                                    n=len(u),
                                    mean=p[u].mean(),
                                    truth=b["win"][u].mean(),
                                )
                            )
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            score(
                rows,
                d,
                groups,
                split,
                "audit",
                {k: costs[k] for k in ("base", "agate", "scaled", "half", "swapped", "wrong")},
                ["win", "log"],
                "base",
            )
            score(rows, d, {"all": groups["all"]}, split, "grid", costs, ["win", "log"], "scaled")
    for key, table in [("audit", rows), ("cal", cal)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasejade" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

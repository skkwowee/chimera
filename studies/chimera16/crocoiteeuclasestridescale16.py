"""Does paired supervision merely rescale the health differential?
Use fixed multipliers and a label-free projection for diagnosis only."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclasestrideedge16 import FILE, NET, OUT, SPLITS, development, sample, score, units
from crocoiteeuclasestridescore16 import pack
from scipy.special import expit


def main():
    d = development()[0]
    z = sample()
    rows = []
    diag = []
    with np.load(FILE) as a, np.load(NET) as f:
        q = a["q"]
        truth = a["actual"] @ SIDE
        win = a["win"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, active=a["duels"] > 0, quiet=a["duels"] == 0))
        weights = 1 / np.bincount(q)[q]
        weights /= weights.sum()
        for split in SPLITS:
            key = split + "_"
            initial = a[key + "combat"]
            base = pack(a, f[key + "base"][:, 0]) @ SIDE
            alt = pack(a, f[key + "swing"][:, 0]) @ SIDE
            scale = (weights * alt) @ base / ((weights * base) @ base)
            shift = alt - base
            residual = alt - scale * base
            diag.append(
                dict(
                    split=split,
                    scale=scale,
                    mean_abs_shift=np.average(abs(shift), weights=weights),
                    explained=1 - (weights * residual) @ residual / ((weights * shift) @ shift),
                )
            )
            pp = {
                "base": base,
                "swing": alt,
                "scale": base * scale,
                "adjusted": base + residual,
                "reverse": base - residual,
                "half": base + shift / 2,
                "extra": base + 2 * shift,
                "zero": base * 0,
            }
            for k in (0.8, 0.9, 0.95, 1.05, 1.1, 1.2):
                pp[str(k)] = k * base
            costs = {
                k: np.c_[
                    (v - truth) ** 2,
                    (expit(initial - v) - win) ** 2,
                    np.logaddexp(0, initial - v) - win * (initial - v),
                ]
                for k, v in pp.items()
            }
            score(rows, d, plan, split, "fixed", costs, ["swing", "win", "nll"], "swing")
            score(
                rows,
                d,
                plan,
                split,
                "residual",
                {k: costs[k] for k in ("adjusted", "scale", "reverse", "base")},
                ["swing", "win", "nll"],
                "base",
            )
    print(diag)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestridescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

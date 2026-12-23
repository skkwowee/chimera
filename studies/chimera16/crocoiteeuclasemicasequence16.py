"""Compare absolute incidence, order given a second death and deadline risks."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load, score
from crocoiteeuclasemicatrade16 import FILE, MODES, OUT, SPLITS


def main():
    rows = []
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    i, g, t, valid, _ = order(b)
    same = valid & (i[:, 0] // 5 == i[:, 1] // 5)
    assert not (streak & ~same).any() and not (same & trade).any()
    obs = np.stack([trade, streak, same, valid], 1)
    y = obs[:, None, :] & (times[:, 1, None, None] <= np.arange(32, 129, 32)[None, :, None])
    with np.load(FILE) as a:
        for split in SPLITS:
            values = {}
            for mode in MODES:
                x = a[split + "_" + mode]
                p = x[:, -1]
                rel = p[:, :3] / p[:, 3, None].clip(min=1e-15)
                values[mode] = np.c_[(p - obs) ** 2, ((x - y) ** 2).mean(1), (rel - obs[:, :3]) ** 2]
                print(split, mode, p[~tie].mean(0).round(5))
            names = ["trade", "streak", "same", "second"]
            for ref in ["zero", "one"]:
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "incidence",
                    {k: v[:, :8] for k, v in values.items()},
                    names + [k + "_time" for k in names],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"second": plan["second"]},
                    split,
                    "conditional",
                    {k: v[:, 8:] for k, v in values.items()},
                    names[:3],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicasequence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Post hoc development sensitivity. Mix entire first-two-event laws using
the original ex ante forecast. No realized event times enter the gate."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load, score
from crocoiteeuclasemicamark16 import FILE, OUT, SPLITS


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    rows = []
    second = times[:, 1] <= 128
    with np.load(FILE) as a:
        for split in SPLITS:
            key = split + "_"
            base = a[key + "plain"]
            p = base[:, 3, 0]
            models = {name: a[key + name] for name in ("plain", "double", "fast", "global")}
            for name, prob in dict(low=p, high=p, activity=base[:, 3, 3] / 3).items():
                w = 1 / (1 + prob / 0.05)
                if name == "high":
                    w = 1 - w
                models[name] = base + (a[key + "strong"] - base) * w[:, None, None]
            values = {}
            for mode, v in models.items():
                pred = v[:, 3, 0]
                timed = (times[:, 1, None] <= np.arange(32, 129, 32)) & trade[:, None]
                values[mode] = np.c_[
                    (pred - trade) ** 2,
                    ((v[:, :, 0] - timed) ** 2).mean(1),
                    (v[:, 3, 1] - streak) ** 2,
                    (v[:, 3, 3] - second) ** 2,
                    -np.log(np.where(trade, pred, 1 - pred).clip(min=1e-10)),
                ]
                print(split, mode, pred[~tie].sum(), trade[~tie].sum())
            for ref in ("plain", "low"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "gate",
                    values,
                    ["trade", "time", "streak", "second", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicagate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

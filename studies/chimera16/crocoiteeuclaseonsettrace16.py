"""Descriptive event study. Compare turns over equal-length intervals.
Turn outcomes require the observer to survive through the last camera read."""

import numpy as np
import pandas as pd
from crocoiteeuclasefirescore16 import development, score, units
from crocoiteeuclaseonsetevent16 import FILE, OUT, sample

NAMES = [
    "prior",
    "last",
    "onset",
    "second",
    "third",
    "fourth",
    "post",
    "change",
    "contact",
    "kill",
    "die",
    "hit",
    "hurt",
]


def main():
    z = sample()
    d = development()[0]
    rows = []
    counts = []
    with np.load(FILE) as a:
        meta = dict(r=z["r"][a["s"]])
        for name in ("fire", "foot"):
            bank = {k[len(name) + 1 :]: a[k] for k in a.files if k.startswith(name + "_")}
            q = bank["q"]
            prior = bank["cue"][:, 0] - bank["control"][:, 0]
            masks = dict(
                all=q >= 0,
                tight=(bank["diff"] <= 8) & (bank["ratio"] <= 0.25),
                blocked=~bank["line"] & ~bank["other_line"],
                near=bank["gap"] <= 1200,
                far=bank["gap"] > 1200,
                solo=bank["solo"],
                clean=~bank["damage"],
                quiet=~bank["own"],
                stable=np.abs(prior) < 2,
                early=bank["when"] <= 4,
                late=bank["when"] > 4,
            )
            for panel, cols in (("camera", slice(0, 8)), ("event", slice(8, None))):
                select = {k: v & bank["alive"] if panel == "camera" else v for k, v in masks.items()}
                for k, v in select.items():
                    if not v.any():
                        continue
                    counts.append(
                        dict(
                            channel=name,
                            panel=panel,
                            scope=k,
                            n=v.sum(),
                            rounds=len(np.unique(q[v])),
                            angle_gap=bank["diff"][v].mean(),
                            log_range_gap=bank["ratio"][v].mean(),
                            delay=bank["when"][v].mean(),
                        )
                    )
                score(
                    rows,
                    d,
                    units(meta, q, select),
                    name,
                    panel,
                    {k: bank[k][:, cols] for k in ("cue", "control")},
                    NAMES[cols],
                    "control",
                )
    for k, table in (("trace", rows), ("support", counts)):
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseonset" + k + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

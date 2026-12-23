"""Score each refresh rule on the same elapsed time and future interval."""

import numpy as np
import pandas as pd
from crocoiteeuclasedriftclock16 import DELAYS, WINDOWS, load, store
from crocoiteeuclasedriftscore16 import OUT, SPLITS, losses, score, units

MODES = (
    "state",
    "fade",
    "hp",
    "flags",
    "stale",
    "step",
    "shot",
    "sound",
    "damage",
    "react",
    "wrong",
    "reverse",
    "sight",
    "combo",
)


def probability(p, h):
    up = p[:, 1 + len(WINDOWS) + h]
    down = p[:, 1 + 2 * len(WINDOWS) + h]
    law = np.c_[down, 1 - up - down, up].clip(0, 1)
    return law / law.sum(1, keepdims=True)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("clock")) as c, np.load(store("refresh")) as net, np.load(store("live")) as live:
        for delay in DELAYS:
            k = str(delay) + "_"
            keep = c[k + "live"]
            age = c[k + "age"]
            y = c[k + "net"]
            groups = units(
                dict(r=ids),
                r,
                dict(all=keep, new=keep & (age < delay), quiet=keep & (age == delay), hot=keep & (age <= 32)),
            )
            for split in SPLITS:
                vals = {}
                for name in MODES:
                    p = (net if name in ("state", "fade") else live)[k + split + "_" + name]
                    vals[name] = np.column_stack(
                        [
                            (p[:, 0].clip(0, 1) - b["win"]) ** 2,
                            *[losses(y[:, h], probability(p, h))[:, 1] for h in range(len(WINDOWS))],
                        ]
                    )
                cols = ["win", "short", "three", "five"]
                for ref in ("flags", "hp"):
                    score(rows, d, dict(all=groups["all"]), split, str(delay), vals, cols, ref)
                part = {k: vals[k] for k in ("hp", "flags", "combo", "react", "wrong", "reverse", "sight")}
                score(rows, d, dict(all=groups["all"]), split, str(delay), part, cols, "react")
                score(
                    rows,
                    d,
                    {k: v for k, v in groups.items() if k in ("new", "quiet")},
                    split,
                    str(delay),
                    {k: vals[k] for k in ("hp", "flags", "state")},
                    cols,
                    "flags",
                )
            print(delay)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftsignal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

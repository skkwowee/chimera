"""Evaluate unconditional game objectives, including trade incidence."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurdata16 import OUT
from crocoiteeuclasespurfield16 import relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]
    r = n["r"]
    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")
    valid = a["state"] < 5
    event = a["kill"] > 0
    trade = a["trade"] > 0
    y = b["win"][src]

    with np.load(store("field")) as field:
        i = field["i"]

    reply = read("reply")
    net = read("choice")

    def total(p):
        return np.bincount(i, weights=p)

    direct = read("direct")
    bench = read("bench")
    rows = []
    for split in SPLITS:
        k = split + "_"
        outcomes = dict(win=y, tap=a["tap"] <= 320, kill=event, trade=trade)
        loss = {
            tag: np.column_stack([(direct[k + task + tag] - target) ** 2 for task, target in outcomes.items()])
            for tag in ["base", "move", "cue", "line", "clock", "lag", "wrong", "route", "rich"]
        }
        turns = {
            name: ((direct[k + "killcue"] * total(net[k + "view"] * reply[k + name]) - trade) ** 2)[:, None]
            for name in ["team", "sight", "range", "support", "both", "stale"]
        }
        turns["blind"] = ((direct[k + "killcue"] * total(net[k + "motion"] * reply[k + "sight"]) - trade) ** 2)[:, None]
        turns["direct"] = loss["cue"][:, 3:]
        controls = ["weak", "ridge", "strong", "live", "compact"]
        for key in controls:
            turns[key] = ((bench[k + key] - trade) ** 2)[:, None]
        for scope, mask in dict(
            all=valid,
            equal=valid & (counts[:, 0] == counts[:, 1]),
            multi=valid & (counts.min(1) > 1),
            late=valid & (n["age"] >= 25 * 64),
        ).items():
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                split,
                loss,
                [
                    ("move", "base"),
                    ("cue", "move"),
                    ("route", "base"),
                    ("route", "line"),
                    ("route", "wrong"),
                    ("route", "lag"),
                    ("clock", "route"),
                    ("rich", "cue"),
                ],
                list(outcomes),
            )
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                split,
                turns,
                [
                    ("sight", "team"),
                    ("sight", "range"),
                    ("sight", "blind"),
                    ("sight", "direct"),
                    ("support", "stale"),
                    ("both", "sight"),
                ]
                + [("sight", key) for key in controls],
                ["chain"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespurscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

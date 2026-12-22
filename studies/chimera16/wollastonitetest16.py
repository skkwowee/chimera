"""Wollastonite. Cue ablations on demos with step coverage.

Include quiet windows. Conditional rows pick the forecast for
the observed first duel retrospectively. Development only.
"""

import numpy as np
import pandas as pd
from wollastoniteanswer16 import decode, development, e, g, goals, m, read
from wollastonitecontrol16 import FILE


def main():
    z, q = read()
    with np.load(FILE) as f:
        for k in ("r", "t", "u", "first", "reply"):
            np.testing.assert_array_equal(q[k], f[k])
        variants = dict(f)
    _, named = goals(q)
    r = z["r"]
    frame = development()[0].iloc[r].reset_index(drop=True)
    with np.load(m.OUT / "demosound-local.npz") as f:
        valid = f["available"][r].astype(bool)
    rows = []
    for split in ("strict", "teams", "maps"):
        arms = {k.split("_")[1]: v for k, v in variants.items() if k.startswith(split + "_")}
        arms["paired"] = q[split + "_paired"]
        scores = {}
        for k, p in arms.items():
            v = decode(p, z)
            scores[k] = np.c_[
                ((v["pair"] - np.eye(51)[q["first"]]) ** 2).sum(1),
                (v["trade"] - (named > 0)) ** 2,
                ((v["name"] - np.eye(11)[named]) ** 2).sum(1),
                ((p[:, 63:] - np.eye(11)[q["reply"]]) ** 2).sum(1),
            ]
        for scope, i in (("covered", np.flatnonzero(valid)), ("first", e.first_crossing(z, valid.astype(float), 0.5))):
            for k in arms:
                if k == "paired":
                    continue
                label = k + "_vs_paired"
                g.summarize(
                    rows,
                    frame.iloc[i],
                    "unconditional",
                    split,
                    scope,
                    label,
                    ["duel", "trade", "name"],
                    scores[k][i, :3],
                    scores["paired"][i, :3],
                )
                j = i[q["first"][i] > 0]
                g.summarize(
                    rows,
                    frame.iloc[j],
                    "conditional",
                    split,
                    scope,
                    label,
                    ["timed_name"],
                    scores[k][j, 3:],
                    scores["paired"][j, 3:],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "wollastonitetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

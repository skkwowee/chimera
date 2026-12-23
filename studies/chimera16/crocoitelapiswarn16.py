"""Score replay triage at fixed budgets including too-late calls."""

import numpy as np
import pandas as pd
from crocoitelapisfactor16 import FILE, development, sample
from crocoitelapisnet16 import LABEL
from crocoitelapisscore16 import OUT, score, top, units


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(LABEL) as b:
        q = a["q"]
        s = a["s"]
        idx = np.arange(len(s))
        groups = units(dict(r=z["r"][s]), idx, dict(all=idx >= 0))
        for split in ("strict", "teams", "maps"):
            for budget in (100, 200, len(idx)):
                costs = {}
                for mode in ("mute", "full", "base", "solo", "wrong", "reverse"):
                    p = a[split + "_" + mode][:, 9]
                    j = top(p, q, ~a["visible"])
                    np.testing.assert_array_equal(q[j], idx)
                    take = np.argsort(-p[j], kind="stable")[:budget]
                    good = a["y"][j, 9] > 0
                    lead = b["kill"][j] - 32
                    counts = np.zeros((len(idx), 5))
                    counts[take] = (
                        np.c_[good, good & (lead >= 16), good & (lead >= 32), good & (lead >= 64), p[j]][take]
                        * len(idx)
                        / budget
                    )
                    costs[mode] = counts
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "top" + str(budget),
                    costs,
                    ["correct", "quarter", "half", "second", "forecast"],
                    "mute",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapiswarn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

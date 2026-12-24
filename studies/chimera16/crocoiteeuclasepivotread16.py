"""Development round Brier at first nonlethal gun contact and later landmarks."""

import numpy as np
import pandas as pd
from crocoiteeuclasepivotscore16 import OUT, SPLITS, panel, score, store, units


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("answer")) as a:
        for delay in ("0", "16", "32"):
            i = a[delay]
            y = b["win"][q[i]]
            groups = units(dict(r=z["r"][b["s"][q[i]]]), np.arange(len(i)), dict(all=np.ones(len(i), bool)))
            for split in SPLITS:
                p = a[split + delay]
                vals = {
                    name: ((v - y) ** 2)[:, None]
                    for name, v in zip(("base", "hit", "response", "duel", "ally"), p.T, strict=True)
                }
                score(rows, d, groups, split, "tick" + delay, vals, ["win"], "hit")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotread.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

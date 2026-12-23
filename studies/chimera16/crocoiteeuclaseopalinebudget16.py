"""Offline ranking at equal clip budgets. Choose one highest score per round before grading."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalinehybrid16 import MODES, SPLITS, path
from crocoiteeuclaseopalineprice16 import OUT, load
from crocoiteeuclaseopalinerace16 import events, truth


def main():
    b, z, _, _ = load()
    label, times, valid = truth(b)
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    y = np.isin(label, [3, 7])
    rows = []
    with np.load(path("hybrid")) as f:
        for split in SPLITS:
            for name in MODES:
                v = events(f[split + "_" + name + "_order"])[:, -1, 2]
                ix = np.lexsort((np.arange(len(r)), t, -v))
                best = np.sort(np.unique(r[ix], return_index=True)[1])
                top = ix[best]
                assert len(np.unique(r[top])) == len(top)
                for cut in (50, 100, 200, 400):
                    flag = top[:cut]
                    use = flag[valid[flag]]
                    hit = use[y[use]]
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            budget=cut,
                            ties=cut - len(use),
                            mean=v[use].mean(),
                            hits=len(hit),
                            false=len(use) - len(hit),
                            first_ms=np.median(times[hit, 0]) * 1000 / 64,
                            second_ms=np.median(times[hit, 1]) * 1000 / 64,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseopalinebudget.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

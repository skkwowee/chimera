"""Delayed first contact at ticks 33-64. No filtering by future events."""

import numpy as np
import pandas as pd
from crocoiteeuclasepeelcompare16 import FILE, OUT, PAIR, PAIRS, development, forecasts, sample, score, units


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p:
        q, j = a["q"], a["j"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0))
        lag = a["hit_ally"].min(1)
        y = (lag > 32) & (lag <= 64)
        for split in ("strict", "teams", "maps"):
            pp = forecasts(a, p, f, split + "_")
            ps = {k: (x[:, :, 0] - x[:, :, 2]).sum(1).clip(0, 1) for k, x in pp.items() if x.shape[2] > 2}
            ps.update(flat=pp["mix"][:, :, 0].sum(1) * 0.5, zero=q * 0)
            costs = {k: ((v - y) ** 2)[:, None] for k, v in ps.items()}
            score(rows, d, groups, split, "late", costs, ["event"], "full")
            for mode, prob in ps.items():
                order = np.lexsort((a["rival"], a["actor"], -prob, j, q))
                for cut in (0.1, 0.2, 0.3):
                    ids = order[prob[order] >= cut]
                    if not len(ids):
                        continue
                    ids = ids[np.unique(q[ids], return_index=True)[1]]
                    rows.append(
                        dict(
                            panel="alerts",
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(ids),
                            forecast=prob[ids].mean(),
                            observed=y[ids].mean(),
                            hits=y[ids].sum(),
                            early=(lag[ids] <= 32).sum(),
                            miss=(lag[ids] > 64).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeellate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

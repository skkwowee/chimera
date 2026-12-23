"""Audit alerts where optional cue channels move round odds.
Keep first qualifying decision and evaluate both forecasts on it."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclasecuecontrol16 import CLOCK, FILE, NET, OUT, SOURCE, SPLITS, pack, predictions
from scipy.special import expit


def main():
    rows = []
    with np.load(FILE) as a, np.load(CLOCK) as c, np.load(NET) as f, np.load(SOURCE) as new:
        q, j = a["q"], a["j"]
        n = len(np.unique(q))
        order = np.lexsort((j, q))
        y = a["win"]
        swing = a["actual"] @ SIDE
        for split in SPLITS:
            key = split + "_"
            pp = predictions(f, c, new, key)
            hp = {k: pack(a, v[:, 0]) @ SIDE for k, v in pp.items()}
            odds = {k: expit(a[key + "combat"] - v) for k, v in hp.items()}
            for mode in ("foot", "rich", "sham", "old", "rotate"):
                p = odds[mode]
                baseline = odds["clean"]
                shift = p - baseline
                for cut in (0.0025, 0.005, 0.01, 0.02):
                    ids = order[abs(shift[order]) >= cut]
                    if not len(ids):
                        continue
                    ids = ids[np.unique(q[ids], return_index=True)[1]]
                    up = shift[ids] > 0

                    def orient(x, up=up, ids=ids):
                        return np.where(up, x[ids], 1 - x[ids])

                    win = orient(y)
                    pos = orient(p)
                    ref = orient(baseline)
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=len(ids),
                            coverage=len(ids) / n,
                            won=win.sum(),
                            observed=win.mean(),
                            forecast=pos.mean(),
                            base=ref.mean(),
                            brier=np.mean((pos - win) ** 2),
                            prior_brier=np.mean((ref - win) ** 2),
                            hp_better=(
                                np.abs(swing[ids] - hp[mode][ids]) < np.abs(swing[ids] - hp["clean"][ids])
                            ).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecueprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

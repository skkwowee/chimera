"""Timing audit of first ally damage relative to sampled rays.
A missing line does not imply a wallbang. The attacker may die on hit."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import m, responses
from crocoiterolealert16 import timing
from crocoitewhonet16 import layout, sample
from crocoitewhowindow16 import FILE as WINDOW


def main():
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    enemy, victim = timing(z)
    q = w[take]
    with np.load(WINDOW) as f:
        np.testing.assert_array_equal(f["w"], w)
        first = f["first"][take]
    soon = hit <= 80
    rows = []
    for key, sel in dict(
        reply=np.isfinite(hit),
        trade=trade,
        early=soon,
        early_live=soon & (hit < death),
        early_late=soon & (hit >= death),
        early_trade=soon & trade,
        first_gap=hit < 32,
        late=(hit > 80) & np.isfinite(hit),
    ).items():
        has = (first <= 80) & (first < enemy[q])
        prior = has & (first < hit)
        near = has & (first == hit)
        later = has & (first > hit)
        no = ~has
        assert (prior.astype(int) + near + later + no == 1).all()
        for side, k in dict(all=u >= 0, t=u < 5, ct=u >= 5).items():
            a = sel & k
            rows.append(
                dict(
                    scope=key,
                    side=side,
                    n=a.sum(),
                    openings=np.unique(r[a]).size,
                    prior=(a & prior).sum(),
                    tie=(a & near).sum(),
                    later=(a & later).sum(),
                    missing=(a & no).sum(),
                    early_finish=(a & no & (enemy[q] == hit) & soon).sum(),
                    first_gap=(a & (hit < 32)).sum(),
                    lead=np.median(hit[a] - 16) / 64 if a.any() else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuegaps.csv", index=False)


if __name__ == "__main__":
    main()

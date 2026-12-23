"""Measure sampled access separately from damage and rank within reports."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import responses
from crocoitepivotscore16 import curves, m, score, units
from crocoitepivottransfer16 import FILE as PRIOR
from crocoitewhobridge16 import FILE, WINDOW, development, layout, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    with np.load(WINDOW) as f:
        first = f["first"][take]
        line = first <= 80
    yes = np.isfinite(hit)
    obs = np.eye(4)[2 * line + yes.astype(int)]
    units0 = units(b, r, dict(all=yes | ~yes, ct=u >= 5, t=u < 5))
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as old:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            direct = bank.pop("direct")[:, 0]
            err = {}
            damage = dict(direct=direct, baseline=curves(old, b, split)["full"])
            for k, p in bank.items():
                chance = p[:, 2:].sum(1)
                damage[k] = p[:, 1] + p[:, 3]
                err[k] = np.c_[((p - obs) ** 2).sum(1), (chance - line) ** 2]
                if k == "full":
                    order = np.lexsort((u, -chance, r))
                    ids0 = order[np.unique(r[order], return_index=True)[1]]
                    for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                        a = ids0[chance[ids0] >= cut]
                        if not len(a):
                            continue
                        hits = a[line[a]]
                        rows.append(
                            dict(
                                panel="call",
                                scope="first",
                                split=split,
                                design=k,
                                n=len(a),
                                cut=cut,
                                hits=len(hits),
                                forecast=chance[a].mean(),
                                observed=line[a].mean(),
                                damage=yes[a].sum(),
                                before=(first[hits] < death[hits]).sum(),
                                lead=np.median(first[hits] - 16) / 64 if len(hits) else np.nan,
                            )
                        )
            score(rows, d, units0, split, "sight", err, ["sum", "line"], "full")
            score(
                rows,
                d,
                units0,
                split,
                "damage",
                {k: ((v - yes) ** 2)[:, None] for k, v in damage.items()},
                ["brier"],
                "full",
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewholink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

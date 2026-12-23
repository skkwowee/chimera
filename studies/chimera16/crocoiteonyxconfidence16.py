"""Conditional name confidence and unconditional false alarms.
Use normalized candidate scores as a heuristic when multiple can cover."""

import numpy as np
import pandas as pd
from crocoiteonyxfollow16 import FILE, OWNER, development, sample
from crocoiteonyxrank16 import OUT, best


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b:
        i = a["i"]
        q = a["q"]
        for split in ("strict", "teams", "maps"):
            for k in (1, 8):
                p = a[split + "_full"][:, k].astype(float)
                truth = a["y"][:, k] > 0
                taken = np.bincount(i, weights=truth) > 0
                j = best(p, i)
                share = p[j] / np.bincount(i, weights=p).clip(1e-9)
                for name, mask in (("all", q >= 0), ("new", ~b["backup"])):
                    for cut in (0, 0.5, 0.7, 0.85):
                        for floor in (0, 0.1, 0.2):
                            ix = np.flatnonzero(mask & (share >= cut) & (p[j] >= floor))
                            if not len(ix):
                                continue
                            order = ix[np.lexsort((-p[j[ix]], q[ix]))]
                            selected = order[np.unique(q[order], return_index=True)[1]]
                            chosen = j[selected]
                            hit = truth[chosen]
                            yes = taken[selected]
                            if not yes.any():
                                continue
                            rows.append(
                                dict(
                                    split=split,
                                    seconds=2 if k == 1 else 5,
                                    group=name,
                                    share=cut,
                                    floor=floor,
                                    rounds=len(a["s"]),
                                    calls=len(selected),
                                    transfers=yes.sum(),
                                    correct=hit.sum(),
                                    conditional=hit[yes].mean(),
                                    share_mean=share[selected[yes]].mean(),
                                    precision=hit.mean(),
                                    forecast=p[chosen].mean(),
                                    no_event=(~yes).sum(),
                                    wrong=(yes & ~hit).sum(),
                                )
                            )
                            if (split, k, name, cut, floor) == ("strict", 1, "new", 0.7, 0.1):
                                for subset in (chosen[hit], chosen[~hit]):
                                    if len(subset):
                                        u = subset[0]
                                        row = i[u]
                                        s = a["s"][q[row]]
                                        print(
                                            d.iloc[z["r"][s]][["map", "round"]].to_dict(),
                                            z["t"][s] + 32,
                                            a["w"][row],
                                            a["u"][u],
                                            p[u],
                                            share[row],
                                            taken[row],
                                            truth[u],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxconfidence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

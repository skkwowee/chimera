"""First threshold crossing per round vs retrospective high-score budgets."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclasesablescore16 import CLOCKS, OUT, SPLITS, file, forecasts, load, local, matched, old, path


def main():
    b, z, _, _ = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    i = np.arange(len(s))
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("lead")) as lead, np.load(local("net")) as f, np.load(old("gradient")) as g:
        for split in SPLITS:
            for h in CLOCKS:
                _, keep = matched(b, a, split, h)
                total = len(np.unique(r[keep]))
                lag = a["lag"] - h
                for margin in (16, 32):
                    pred = forecasts(f, lead, g[split] * 1.025, split, h, margin, a["live"])
                    for role in ("any", "return"):
                        for name, p in pred.items():
                            slot = p.argmax(1) if role == "any" else a["killer"]
                            v = p[i, slot]
                            y = a["y"][i, slot]
                            order = np.flatnonzero(keep)
                            order = order[np.lexsort((s[order], t[order], -v[order]))]
                            top = order[np.sort(np.unique(r[order], return_index=True)[1])]
                            for cut in (0.15, 0.25, 0.35, 100, 200):
                                u = first(z, s, h, slot, v, keep, cut) if cut < 1 else top[:cut]
                                if not len(u):
                                    continue
                                hit = u[y[u] & (lag[u] >= margin)]
                                early = u[y[u] & (lag[u] < margin)]
                                miss = u[~y[u]]
                                assert len(u) == len(hit) + len(early) + len(miss)
                                rows.append(
                                    dict(
                                        role=role,
                                        split=split,
                                        h=h,
                                        margin=margin,
                                        name=name,
                                        cut=cut,
                                        eligible=total,
                                        n=len(u),
                                        hits=len(hit),
                                        late=len(early),
                                        miss=len(miss),
                                        coverage=len(u) / total,
                                        predicted=v[u].mean(),
                                        precision=len(hit) / len(u),
                                        ms=np.median(lag[hit]) * 1000 / 64 if len(hit) else np.nan,
                                    )
                                )
                                if split == "strict" and cut == 0.25 and name in ("gate", "both", "soft"):
                                    for ix in (hit, early, miss):
                                        if len(ix):
                                            j = ix[0]
                                            print(
                                                role,
                                                name,
                                                h,
                                                margin,
                                                r[j],
                                                t[j] + h,
                                                slot[j],
                                                v[j],
                                                lag[j],
                                                np.flatnonzero(a["y"][j]),
                                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesablealerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

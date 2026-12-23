"""Nearby supporters. Compare before-death protection and revenge timings."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import FILE, development, g, prepare, responses, sample
from crocoitepivotscore16 import curves, fit, m, scopes, score, units


def main():
    d = development()[0]
    z = sample()
    b, r, u, make = prepare(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    yes = np.isfinite(hit)
    y = yes.astype(float)
    group = units(b, r, dict(all=yes | ~yes, ct=u >= 5, t=u < 5, damage=np.isin(b["r"][r], scopes(d, b)["damage"][0])))
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            raw = curves(f, b, split)
            ps = {"direct": raw.pop("direct")[:, 0]}
            ps.update({k: 1 - p[:, 3] for k, p in raw.items()})
            folds = cv[0][:, r], cv[1][:, r]
            for name in ("full", "simple", "distance", "stale", "wrong", "mute", "source", "still"):
                ps["lr_" + name] = fit(make(name), y, folds)
            err = {k: ((p - y) ** 2)[:, None] for k, p in ps.items()}
            for ref in ("full", "lr_full"):
                score(rows, d, group, split, "counter_" + ref, err, ["hit"], ref)
            err = {k: np.c_[(p[:, 0] - protect) ** 2, (p[:, :2].sum(1) - clean) ** 2] for k, p in raw.items()}
            score(rows, d, group, split, "timing", err, ["protect", "clean"], "full")
            for k in ("full", "lr_full", "lr_simple", "direct", "protect"):
                p = ps[k] if k != "protect" else raw["full"][:, 0]
                valid = protect if k == "protect" else yes
                sel = np.lexsort((u, -p, r))
                sel = sel[np.unique(r[sel], return_index=True)[1]]
                for cut in (0.10, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                    a = sel[p[sel] >= cut]
                    if not len(a):
                        continue
                    good = a[valid[a]]
                    rows.append(
                        dict(
                            panel="call",
                            scope="best",
                            split=split,
                            design=k,
                            cut=cut,
                            n=len(a),
                            hits=len(good),
                            forecast=p[a].mean(),
                            observed=valid[a].mean(),
                            protect=protect[a].sum(),
                            clean=clean[a].sum(),
                            later=(yes[a] & (hit[a] >= death[a])).sum(),
                            trade=trade[a].sum(),
                            lead=np.median(hit[good] - 16) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and k == "lr_full" and cut == 0.3:
                        for status in (protect, yes & trade, ~yes):
                            for j in a[status[a]][:2]:
                                info = d.iloc[b["r"][r[j]]]
                                print(
                                    info.demo,
                                    info["round"],
                                    b["t"][r[j]] + 16,
                                    b["i"][r[j]],
                                    b["j"][r[j]],
                                    u[j],
                                    p[j],
                                    hit[j],
                                    death[j],
                                    trade[j],
                                    protect[j],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotanswer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

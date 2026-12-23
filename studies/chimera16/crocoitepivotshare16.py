"""Same out-of-sample opening supporters with wider training support."""

import numpy as np
import pandas as pd
from crocoitepivotscore16 import curves, fit, m, score, units
from crocoitepivottransfer16 import FILE, build, development, g, prepare, responses, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, y, take, masks = build(z)
    obs = y[take].astype(float)
    _, _, _, make = prepare(z)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    group = units(b, r, dict(all=obs >= 0, t=u < 5, ct=u >= 5))
    rows = []
    with np.load(FILE) as f:
        for (split, cv), (tag, small) in zip(
            g.clocks(d, dict(r=np.array([], int)), z["r"]), g.clocks(d, dict(r=np.array([], int)), b["r"]), strict=True
        ):
            assert split == tag
            bank = curves(f, b, split)
            for key in ("full", "wrong", "stale", "sequence", "hidden", "opening"):
                x = xx.get(key, xx["full"])
                tr = cv[0][:, w] & masks.get(key, masks["all"])
                bank["linear_" + key] = fit(x, y.astype(float), (tr, cv[1][:, w]))[take]
            bank["local"] = fit(make("full"), obs, (small[0][:, r], small[1][:, r]))
            loss = {k: ((p - obs) ** 2)[:, None] for k, p in bank.items()}
            for ref in ("full", "sequence", "linear_full"):
                score(rows, d, group, split, "transfer_" + ref, loss, ["brier"], ref)
            for k in ("full", "sequence", "linear_full", "hidden", "opening"):
                p = bank[k]
                ids = np.lexsort((u, -p, r))
                ids = ids[np.unique(r[ids], return_index=True)[1]]
                for cut in (0.2, 0.3, 0.4, 0.5):
                    a = ids[p[ids] >= cut]
                    if not len(a):
                        continue
                    pos = a[obs[a] > 0]
                    rows.append(
                        dict(
                            panel="call",
                            scope="opening",
                            design=k,
                            split=split,
                            n=len(a),
                            cut=cut,
                            forecast=p[a].mean(),
                            hits=len(pos),
                            observed=obs[a].mean(),
                            clean=clean[a].sum(),
                            protect=protect[a].sum(),
                            trade=trade[a].sum(),
                            late=(hit[pos] >= death[pos]).sum(),
                            lead=np.median(hit[pos] - 16) / 64 if len(pos) else np.nan,
                        )
                    )
                    if k == "sequence" and cut == 0.3 and split == "strict":
                        for mask in (protect, trade, ~np.isfinite(hit)):
                            for j in a[mask[a]][:2]:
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotshare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

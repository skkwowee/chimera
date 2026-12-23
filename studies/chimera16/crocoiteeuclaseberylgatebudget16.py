"""Fixed-budget retrospective named support and obstruction diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatescore16 import load
from crocoiteeuclaseberylgatespace16 import FILE, OUT, RAY, SPLITS, dataset
from crocoitefeedscore16 import first


def main():
    c = dataset()
    _, _, d, _ = load()
    rid = c["rid"]
    n = np.arange(len(rid))
    valid = c["unique"] & ~c["prior"]
    _, g = np.unique(d.series.to_numpy()[rid], return_inverse=True)
    m = g.max() + 1
    counts = np.random.default_rng(248).multinomial(m, np.ones(m) / m, size=3000)

    def draws(ix):
        return counts @ np.bincount(g[ix], minlength=m)

    with np.load(RAY) as a:
        q = dict(a)
    wall = ~(q["nowview"] | q["nowveil"])
    lateral = q["side1"] | q["side-1"] | q["side2"] | q["side-2"]
    blind = c["live"] & wall & lateral
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            bank = {
                mode: f[split + "_" + mode].astype(float).sum(2)
                for mode in ("side", "pad", "occlusion", "both", "escape", "all", "wrong")
            }
            for budget in (50, 100, 200, 400):
                ranks = {}
                for mode, p in bank.items():
                    pick = p.argmax(1)
                    pred = p.max(1)
                    ix = first(rid, -pred, valid & (pred > 0), pred)
                    ix = ix[np.argsort(-pred[ix], kind="stable")[:budget]]
                    assert len(ix) == budget and len(np.unique(rid[ix])) == budget
                    hit = c["winner"][n, pick]
                    h = ix[hit[ix]]
                    miss = ix[~hit[ix]]
                    samples = draws(h) / draws(ix).clip(min=1)
                    ranks[mode] = dict(
                        hits=len(h),
                        mean=pred[ix].mean(),
                        precision=hit[ix].mean(),
                        false=len(miss),
                        blocked_reachable=blind[ix, pick[ix]].sum(),
                        via_side=blind[h, pick[h]].sum(),
                        before=c["before"][h].sum(),
                        after=c["after"][h].sum(),
                        traded=c["traded"][h].sum(),
                        samples=samples,
                    )
                    if mode == "side" and budget == 200 and split == "strict":
                        for v in (h[c["before"][h]], h[c["traded"][h]], miss):
                            for j in v[blind[v, pick[v]]][:2]:
                                k = pick[j]
                                print(
                                    "case",
                                    c["row"][j],
                                    5 * c["focal"][j] + c["slot"][j],
                                    pred[j],
                                    bank["occlusion"][j, k],
                                    c["mates"][j, k],
                                    hit[j],
                                    *[c[key][j] for key in ("allylag", "death", "lost", "traded")],
                                    *[q[key][j, k] for key in ("side-1", "side1", "side-2", "side2")],
                                )
                ref = ranks["side"]["samples"]
                for mode, stats in ranks.items():
                    lo, hi = np.quantile(ref - stats.pop("samples"), [0.025, 0.975])
                    rows.append(
                        dict(split=split, budget=budget, mode=mode, **stats, side_minus_low=lo, side_minus_high=hi)
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseberylgatebudget.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

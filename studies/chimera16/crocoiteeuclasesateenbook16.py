"""One delayed bookmark per round. Score reversals, premature contacts and absent events."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateenjudge16 import OUT, data, folds, pairs, read, store, weave


def main():
    b, d, src, n, roster = data()
    a = read("data", weave)
    e, rev, _, _ = pairs(a)
    i = a["i"][e]
    u, v = a["u"][e], a["v"][e]
    r = a["r"][i]
    tick = a["tick"][i]
    multi = roster["live"].reshape(-1, 2, 5).sum(2).min(1) > 1
    eligible = (i < len(src)) & multi[i.clip(max=len(src) - 1)]
    event = a["yes"][i]
    left = (a["actor"][i] == u) & (a["victim"][i] == v)
    right = (a["actor"][i] == v) & (a["victim"][i] == u)
    delay = a["dt"][i]
    late = delay > 32
    pair = (left | right) & late
    stage = read("stage", store)
    focus = read("focus", store)
    rows = []
    for k, _, _ in folds(b, src):
        for tag, q in [
            ("stage", stage[k + "motionlate"]),
            ("direct", stage[k + "motiondirect"]),
            ("focus", focus[k + "focuslate"]),
        ]:
            p = q[e] + q[rev]
            for cut in [0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
                ids = np.flatnonzero(eligible & (p >= cut))
                order = ids[np.lexsort((-p[ids], tick[ids], r[ids]))]
                pick = order[np.unique(r[order], return_index=True)[1]]
                if len(pick) < 2:
                    continue
                hit = pick[pair[pick]]
                s, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                w = np.random.default_rng(162).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)
                lo, hi = np.quantile(w @ np.bincount(g, pair[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        rounds=len(np.unique(r[eligible])),
                        possible=len(np.unique(r[eligible & pair])),
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        correct=sum((q[e[hit]] > q[rev[hit]]) == left[hit]),
                        early=sum(event[pick] & ~late[pick]),
                        absent=sum(~event[pick]),
                        other=sum(event[pick] & late[pick] & ~pair[pick]),
                        trades=sum(a["reply"][i[hit]] <= 128),
                        observed=len(hit) / len(pick),
                        expected=p[pick].mean(),
                        lo=lo,
                        hi=hi,
                        median=np.median(delay[hit]) / 64 if len(hit) else np.nan,
                        second=sum(delay[hit] >= 64),
                    )
                )
                if tag == "stage" and cut == 0.2 and k == "strict_":
                    for group in [hit, hit[a["reply"][i[hit]] <= 128], pick[~pair[pick]]]:
                        for j in group[np.argsort(-p[group])[:3]]:
                            h = i[j]
                            print(
                                r[j],
                                tick[j],
                                u[j],
                                v[j],
                                p[j],
                                q[e[j]],
                                a["actor"][h],
                                a["victim"][h],
                                delay[j],
                                a["reply"][h],
                                a["responder"][h],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Can a pre-event bookmark anticipate a sightline opening? Audit precision at distinct call times."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateenjudge16 import OUT, data, folds, pairs, read, store, weave
from crocoiteeuclasesateenstage16 import pop


def main():
    b, d, src, n, roster = data()
    a = read("data", weave)
    f = read("field", pop)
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
    focus = read("focus", store)
    ray = read("ray", pop)["drift"]
    blocked = ~(f["clear"][e] | f["clear"][rev])
    opening = (ray[e] | ray[rev]).any(1)
    smoke = a["smoke0"][i, u, v] | a["smoke0"][i, v, u]
    actions = read("field", store)["full"]
    cue = (actions[e] | actions[rev]).any(1)
    rows = []
    for k, _, _ in folds(b, src):
        q = focus[k + "focuslate"]
        early = np.bincount(a["i"], focus[k + "focusearly"])[i]
        p = q[e] + q[rev]
        side = np.maximum(q[e], q[rev]) / p
        for tag, mask in [
            ("all", eligible),
            ("blocked", blocked),
            ("line", ~blocked),
            ("opening", blocked & opening & ~smoke),
            ("still", blocked & ~opening & ~smoke),
            ("quiet", ~cue),
            ("cue", cue),
            ("slow", early < 0.08),
            ("likely", side >= 0.75),
            ("even", side < 0.6),
        ]:
            for cut in [0.12, 0.2, 0.3]:
                ids = np.flatnonzero(eligible & mask & (p >= cut))
                order = ids[np.lexsort((-p[ids], tick[ids], r[ids]))]
                pick = order[np.unique(r[order], return_index=True)[1]]
                if len(pick) < 10:
                    continue
                hit = pick[pair[pick]]
                s, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                w = np.random.default_rng(162).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)
                lo, hi = np.quantile(w @ np.bincount(g, pair[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        scope=tag,
                        cut=cut,
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        correct=sum((q[e[hit]] > q[rev[hit]]) == left[hit]),
                        early=sum(event[pick] & ~late[pick]),
                        absent=sum(~event[pick]),
                        trades=sum(a["reply"][i[hit]] <= 128),
                        observed=len(hit) / len(pick),
                        expected=p[pick].mean(),
                        lo=lo,
                        hi=hi,
                        median=np.median(delay[hit]) / 64 if len(hit) else np.nan,
                        second=sum(delay[hit] >= 64),
                    )
                )
                if tag == "opening" and cut == 0.2 and k == "strict_":
                    for group in [hit, pick[~pair[pick]]]:
                        for j in group[np.argsort(-p[group])[:3]]:
                            h = i[j]
                            print(
                                r[j],
                                tick[j],
                                u[j],
                                v[j],
                                p[j],
                                a["actor"][h],
                                a["victim"][h],
                                delay[j],
                                a["reply"][h],
                                a["responder"][h],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenscreen.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""First-call policies for projected sightline openings. Paired series resampling with changing coverage."""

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
    left = (a["actor"][i] == u) & (a["victim"][i] == v)
    right = (a["actor"][i] == v) & (a["victim"][i] == u)
    delay = a["dt"][i]
    pair = (left | right) & (delay > 32)
    blocked = ~(f["clear"][e] | f["clear"][rev])
    smoke = a["smoke0"][i, u, v] | a["smoke0"][i, v, u]
    ray = read("ray", pop)
    lag = read("lag", pop)
    hidden = blocked & ~smoke
    rules = dict(all=eligible, hidden=hidden)
    for tag, path in [
        ("open", ray["drift"]),
        ("lag", lag["lag"]),
        ("wrong", ray["wrong"]),
        ("reverse", lag["reverse"]),
    ]:
        rules[tag] = hidden & (path[e] | path[rev]).any(1)
    levels, g = np.unique(d.series.to_numpy()[np.unique(r[eligible])], return_inverse=True)
    bank = np.full(len(d), -1)
    bank[np.unique(r[eligible])] = g
    w = np.random.default_rng(218).multinomial(len(levels), np.ones(len(levels)) / len(levels), size=3000)
    rows = []
    for k, _, _ in folds(b, src):
        for tag, probs in [
            ("focus", read("focus", store)[k + "focuslate"]),
            ("stage", read("stage", store)[k + "motionlate"]),
            ("direct", read("stage", store)[k + "motiondirect"]),
        ]:
            p = probs[e] + probs[rev]
            for cut in [0.12, 0.2, 0.3]:
                calls = {}
                for name, rule in rules.items():
                    idx = np.flatnonzero(eligible & rule & (p >= cut))
                    order = idx[np.lexsort((-p[idx], tick[idx], r[idx]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    hit = pair[pick]
                    data_by_series = np.stack(
                        [
                            np.bincount(bank[r[pick]], x, minlength=len(levels))
                            for x in [np.ones(len(hit)), hit, hit & (delay[pick] >= 64)]
                        ],
                        1,
                    )
                    calls[name] = data_by_series
                for name, j in calls.items():
                    if name == "open":
                        continue
                    x = calls["open"]
                    first, second = w @ x, w @ j
                    for endpoint, leftval, rightval in [
                        ("precision", first[:, 1] / first[:, 0], second[:, 1] / second[:, 0]),
                        ("hits", first[:, 1], second[:, 1]),
                        ("false", first[:, 0] - first[:, 1], second[:, 0] - second[:, 1]),
                        ("second", first[:, 2], second[:, 2]),
                    ]:
                        lo, hi = np.quantile(leftval - rightval, [0.025, 0.975])
                        a1, b1, s1 = x.sum(0)
                        a2, b2, s2 = j.sum(0)
                        rows.append(
                            dict(
                                split=k[:-1],
                                tag=tag,
                                cut=cut,
                                control=name,
                                endpoint=endpoint,
                                calls=a1,
                                controlcalls=a2,
                                hits=b1,
                                controlhits=b2,
                                second=s1,
                                controlsecond=s2,
                                precision=b1 / a1,
                                controlprecision=b2 / a2,
                                lo=lo,
                                hi=hi,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateengate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

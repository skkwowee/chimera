"""At the first new gun death, re-anchor to a fresh same-fold snapshot.
All evaluation ends at the original two-second deadline."""

import numpy as np
import pandas as pd
from crocoiteeuclasesphenelive16 import update
from crocoiteeuclasesphenenet16 import ANGLE, links, modifiers
from crocoiteeuclasesphenenet16 import FILE as NET
from crocoiteeuclasesphenescore16 import COVER, OUT, SPLITS, graph, labels, load, m, score, units
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    y, v, t, _, tie = labels(b, z)
    f, g, _, _, normal, reply, again = graph(b)
    ix = f.argmax(1)
    n = np.arange(len(ix))
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    start = z["t"][s]
    tick = start + t[:, 0]
    key = r.astype(np.int64) * 10**8 + start
    uniq, loc, num = np.unique(key, return_index=True, return_counts=True)
    pos = np.searchsorted(uniq, key + t[:, 0]).clip(max=len(uniq) - 1)
    nxt = loc[pos]
    valid = (t[:, 0] <= 128) & ~tie
    ok = valid & (num[pos] == 1) & (key[nxt] == key + t[:, 0])
    i, j, h, rr, ss = links()
    assert (b["killer"][nxt[ok]] == j[ix[ok]]).all()
    follow = g.any(1)
    check = t[nxt, 0] + t[:, 0] <= 128
    assert np.all(check[ok] == follow[ok])
    assert np.all(g[ok & follow] == f[nxt[ok & follow]])
    print(valid.sum(), ok.sum(), np.unique(r[ok]).size)
    cuts = units(dict(r=ids), r, dict(matched=ok, fast=ok & (t[:, 0] <= 32), slow=ok & (t[:, 0] > 64)))
    rows = []
    calls = []
    with np.load(ANGLE) as a:
        features = dict(a)
    delta = np.zeros((len(ix), 50, 12), dtype="f")
    x = modifiers(features, "angle")[n, ix]
    delta[n[:, None], rr[ix], :6] = x
    delta[n[:, None], ss[ix], 6:] = x
    allow = (normal | reply | again)[ix]
    elapsed = t[:, 0].clip(max=128)
    with np.load(NET) as a, np.load(COVER) as c:
        for split in SPLITS:
            fold = b[split + "_te"].argmax(0)
            assert np.all(fold[nxt[ok]] == fold[ok])
            key = split + "_angle"
            w = a[key + "_w"][fold]
            stale = update(a, key, w, delta, allow, elapsed)
            fresh = update({key: a[key][nxt]}, key, 0 * w, delta, allow, elapsed)
            rates = {key: c[split + "_cover_rate"].reshape(len(ix), 50, 4)[nxt]}
            other = update(rates, key, w * 0, delta, allow, elapsed)
            preds = dict(stale=stale, fresh=fresh, blend=0.5 * (stale + fresh), cover=other)

            val = {}
            # Swap subsets of hazards before competing-risk normalization.
            from crocoiteeuclaseberylgatejoint16 import rotate

            base = a[key].astype(float) * np.exp(np.einsum("nki,nij->nkj", delta, w).clip(-3, 3))
            latest = a[key][nxt].astype(float)
            alt = rotate(b["alive"][nxt])[n, j[ix]]
            wrong = (i[None] == alt[:, None]) | (j[None] == alt[:, None])
            both = reply[ix] | again[ix]
            for name, mask in dict(
                incoming=reply[ix], outgoing=again[ix], shooter=both, other=~both, wrong=wrong
            ).items():
                mix = np.where(mask[:, :, None], latest, base)
                preds[name] = update({key: mix}, key, w * 0, delta, allow, elapsed)

            def norm(x):
                return x / x.sum(1, keepdims=True).clip(1e-30)

            preds["pace"] = norm(stale) * fresh.sum(1, keepdims=True)
            preds["allocation"] = norm(fresh) * stale.sum(1, keepdims=True)
            odds = {}
            side = np.where(np.arange(50) < 25, -1.0, 1.0)
            truth = g @ side
            price = np.zeros((len(n), 3))
            state = np.zeros(len(n))
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                train = tr & ok
                xx, st = m.transform(b["state"][nxt], train)
                xt = st(b["state"][nxt][te])
                xx = np.c_[xx, elapsed[train] / 64]
                xt = np.c_[xt, elapsed[te] / 64]
                state[te] = m.expit(xt @ m.logistic(xx, b["win"][train], penalty=120))
                coef = m.logistic(np.c_[xx, 4 * truth[train]], b["win"][train], penalty=120)
                price[te] = m.expit((xt @ coef[:-1])[:, None] + np.array([-4, 0, 4]) * coef[-1])
            odds["state"] = ((state - b["win"]) ** 2)[:, None]
            for mode, e in preds.items():
                p = (e * reply[ix]).sum(1)
                q = (e * again[ix]).sum(1)
                a1 = e[:, :25].sum(1)
                a2 = e[:, 25:].sum(1)
                win = (price * np.c_[a1, 1 - a1 - a2, a2]).sum(1)
                odds[mode] = ((win - b["win"]) ** 2)[:, None]
                val[mode] = np.c_[
                    (p - y) ** 2, (q - v) ** 2, (a1 + a2 - follow) ** 2, ((e - g) ** 2).sum(1), (e @ side - truth) ** 2
                ]
                if mode != "fresh":
                    continue
                for name, risk, label in [("trade", p, y), ("repeat", q, v)]:
                    for cut in [0.2, 0.4, 0.6]:
                        pick = first(r, tick, ok & (risk >= cut), start)
                        hit = pick[label[pick]]
                        miss = pick[~label[pick]]
                        if len(pick) == 0:
                            continue
                        calls.append(
                            dict(
                                split=split,
                                kind=name,
                                cut=cut,
                                rounds=len(np.unique(r[ok])),
                                calls=len(pick),
                                mean=risk[pick].mean(),
                                hits=len(hit),
                                lead=np.median(t[hit, 1] - t[hit, 0]) * 1000 / 64 if len(hit) else np.nan,
                            )
                        )
                        if split == "strict" and cut == 0.4 and len(hit) and len(miss):
                            for l in [hit[0], miss[0]]:
                                print(
                                    name,
                                    ids[r[l]],
                                    tick[l],
                                    ix[l],
                                    risk[l],
                                    t[l, :2],
                                    g[l].argmax() if g[l].any() else -1,
                                )
            for ref in ["fresh", "stale"]:
                score(rows, d, cuts, split, "update", val, ["trade", "repeat", "next", "link", "margin"], ref)
                score(rows, d, cuts, split, "price", odds, ["win"], ref)
    for suffix, table in [("refresh", rows), ("alerts", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasesphene" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

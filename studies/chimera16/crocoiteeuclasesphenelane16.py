"""Incoming link updates by change in estimated sight.
All evaluation ends at the original two-second deadline."""

import numpy as np
import pandas as pd
from crocoiteeuclasesphenelive16 import update
from crocoiteeuclasesphenenet16 import ANGLE, links, modifiers
from crocoiteeuclasesphenenet16 import FILE as NET
from crocoiteeuclasesphenescore16 import OUT, SPLITS, graph, labels, load, score, units


def main():
    b, z, d, _ = load()
    y, v, t, _, tie = labels(b, z)
    f, g, _, _, normal, reply, again = graph(b)
    ix = f.argmax(1)
    n = np.arange(len(ix))
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    start = z["t"][s]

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
    from crocoitefeednet16 import degrees

    def sight(a):
        x = z["x"][s[a], 4]
        attacker = j[ix]
        cone = degrees(x)[n[:, None], h[ix], attacker[:, None]] <= 55
        ray = z["view"][s[a], 3][n[:, None], h[ix], attacker[:, None]]
        return cone & ray & (x[n[:, None], h[ix], 14] <= 0) & b["mask"][nxt, attacker]

    before = sight(n)
    now = sight(nxt)
    new = now & ~before
    lost = before & ~now
    changed = (new | lost).any(1)
    cuts = units(
        dict(r=ids),
        r,
        dict(
            all=ok,
            opened=ok & new.any(1),
            closed=ok & lost.any(1),
            unchanged=ok & ~changed,
            neither=ok & ~(now | before).any(1),
        ),
    )
    print(
        [(m.sum(), y[m].sum()) for m in (ok & new.any(1), ok & lost.any(1), ok & ~changed, ok & ~(now | before).any(1))]
    )
    rows = []
    with np.load(ANGLE) as a:
        features = dict(a)
    delta = np.zeros((len(ix), 50, 12), dtype="f")
    x = modifiers(features, "angle")[n, ix]
    delta[n[:, None], rr[ix], :6] = x
    delta[n[:, None], ss[ix], 6:] = x
    allow = (normal | reply | again)[ix]
    elapsed = t[:, 0].clip(max=128)
    with np.load(NET) as a:
        for split in SPLITS:
            fold = b[split + "_te"].argmax(0)
            assert np.all(fold[nxt[ok]] == fold[ok])
            key = split + "_angle"
            w = a[key + "_w"][fold]
            base = a[key].astype(float) * np.exp(np.einsum("nki,nij->nkj", delta, w).clip(-3, 3))
            latest = a[key][nxt].astype(float)
            val = {}
            for mode, selected in dict(
                stale=new & False,
                opened=new,
                closed=lost,
                changed=new | lost,
                stable=~(new | lost),
                incoming=new | True,
            ).items():
                mask = np.zeros_like(allow)
                mask[n[:, None], rr[ix]] = selected
                mix = np.where(mask[:, :, None], latest, base)
                e = update({key: mix}, key, w * 0, delta, allow, elapsed)
                p = (e * reply[ix]).sum(1)
                val[mode] = np.c_[(p - y) ** 2, ((e - g) ** 2).sum(1)]
            for ref in ["stale", "incoming"]:
                score(rows, d, cuts, split, "lane", val, ["trade", "link"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesphenelane.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

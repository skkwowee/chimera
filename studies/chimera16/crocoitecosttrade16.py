"""Prospective trade probabilities and chronological alarms on directed pairs."""

import numpy as np
import pandas as pd
from crocoitecostnet16 import rotate
from crocoitefrontfirst16 import earliest
from crocoiterouteeval16 import EDGE, OUT, TEN, development, g, sample, score, units


def pair(b, e):
    ix, w, p = e["ix"], e["w"], e["p"]
    q = b["q"][ix]
    live = b["live"]
    lookup = np.full((*live.shape, 10), -1)
    lookup[q, w, p] = np.arange(len(q))
    rev = lookup[q, p, w]
    assert (rev >= 0).all()
    np.testing.assert_array_equal(e["y"][:, 9], e["y"][rev, 10])
    other = rotate(live)[q, p]

    def make(split, mode):
        a = e[split + "_" + mode].astype(float)

        def allies(v):
            mat = np.zeros(lookup.shape)
            mat[q, w, p] = v
            return (mat.sum(1)[:, None, :] - mat).clip(0, 1)

        kill = a[:, 7]
        dead = a[:, 8]
        price = (dead + kill[rev]) / 2
        ally = allies(kill)
        threat = ally[q, w, p]
        prod = price * threat
        mix = (a[:, 9] + a[rev, 10]) / 2
        return dict(
            product=prod,
            wrong=price * ally[q, w, other],
            victim=dead * threat,
            killer=kill[rev] * threat,
            symmetric=price * allies((kill + dead[rev]) / 2)[q, w, p],
            direct=a[:, 9],
            reverse=a[rev, 10],
            mix=mix,
            blend=(prod + mix) / 2,
            union=price * np.minimum(1, threat * 2),
        )

    return q, w, p, make


def timing(z, s, w, p):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    keys = np.r_[np.sort((100 * r[ok].astype(np.int64) + dst[ok]) * 10**7 + t[ok]), 10**18]
    base = 100 * z["r"][s].astype(np.int64)

    def lag(u):
        clock = (base + u) * 10**7 + z["t"][s] + 32
        return keys[np.searchsorted(keys, clock, "right")] - clock

    return lag(w), lag(p)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e:
        q, w, p, make = pair(b, e)
        s, i, j = b["s"], b["i"], b["j"]
        init = earliest(z, s, np.full_like(s, 32), i, j, s >= 0)
        s = s[q]
        y = e["y"][:, 9]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        duel = ((w == i[q]) & (p == j[q])) | ((w == j[q]) & (p == i[q]))
        at, back = timing(z, s, w, p)
        assert ((back[y > 0] > at[y > 0]) & (back[y > 0] <= 96)).all()
        plan = units(dict(r=ids), r, dict(all=q >= 0, first=init[q], duel=duel, other=~duel))
        tick = z["t"][s] + 32
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            a = make(split, "full")
            for mode in ("none", "mute"):
                a[mode] = make(split, mode)["product"]
            score(
                rows, d, plan, split, "pair", {k: ((v - y) ** 2)[:, None] for k, v in a.items()}, ["trade"], "product"
            )
            for name, v in a.items():
                if name not in ("product", "mix", "reverse", "symmetric", "wrong"):
                    continue
                for cut in (0.025, 0.05, 0.1, 0.15, 0.2):
                    u = np.flatnonzero(v >= cut)
                    order = u[np.lexsort((p[u], w[u], s[u], -v[u], tick[u], r[u]))]
                    first = order[np.unique(r[order], return_index=True)[1]]
                    if not len(first):
                        continue
                    hit = first[y[first] > 0]
                    death = first[e["y"][first, 8] > 0]
                    rows.append(
                        dict(
                            panel="calls",
                            scope="all",
                            design=name,
                            split=split,
                            n=len(first),
                            possible=len(ids),
                            cut=cut,
                            forecast=v[first].mean(),
                            hits=len(hit),
                            death=len(death),
                            early=(at[hit] >= 16).sum(),
                            lead=np.median(at[hit]) if len(hit) else np.nan,
                            gap=np.median(back[hit] - at[hit]) if len(hit) else np.nan,
                        )
                    )
                    if cut == 0.1 and name == "product" and split == "strict":
                        for group in (hit, death[y[death] == 0], first[e["y"][first, 8] == 0]):
                            for t in group[:2]:
                                print(
                                    d.iloc[ids[r[t]]][["demo", "round"]].tolist(),
                                    tick[t],
                                    w[t],
                                    p[t],
                                    v[t],
                                    at[t],
                                    back[t],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecosttrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

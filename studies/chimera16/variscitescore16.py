"""Variscite. Strict primary summed Brier over 50 lead-qualified
directed damage pairs plus null. Other events remain negatives. Keep
mass fixed to Meeting for assignment and direction controls. Conditional
ranking and direction scores are diagnostic on actual clean pairs.
Resample whole series, holding the fitted development models fixed.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development, first
from unakitescore16 import contacts
from variscitenet16 import MAIN, OUT, REV, SPLITS, TEST, K, V, load, path, targets


def read(z, s, key, source=path):
    with np.load(source(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    return i, p[:, :1050].reshape(-1, 3, 50, 7), p[:, -1]


def unordered(p):
    return p[:, :25] + p[:, REV[:25]]


def both(p):
    return np.c_[p, p[:, REV[25:]]]


def scores(z, t, i, p, win, ref):
    x = t["edge"][i]
    early = t["phase"][i] == 0
    clean = t["phase"][i] == 2
    id = np.where(clean, x, 50)
    e = x.clip(max=49)
    end = t["end"][i]
    u = np.where(x < 25, x, REV[e])
    r = np.arange(len(i))
    by = p.sum(3).astype(float)
    c = by[:, 2]
    base = ref[:, 2].sum(2).astype(float)
    mass = c.sum(1)
    fixed = c * (base.sum(1) / mass.clip(1.0e-15))[:, None]
    sides = base / both(unordered(base)).clip(1.0e-15)
    cond = c / both(unordered(c)).clip(1.0e-15)

    def cat(q, y):
        q = q.reshape(len(y), -1)
        a = np.c_[q, 1 - q.sum(1)]
        return 1 + (a * a).sum(1) - 2 * a[r, y]

    def binary(prob, y):
        return (prob - y) ** 2

    marked = c * (z["i"][i, None] == K)
    peer = (z["i"][i, None] != V) & (z["i"][i, None] // 5 == V // 5)
    edge = by.sum(1)
    return dict(
        clean=cat(c, id),
        meeting=cat(unordered(c), np.where(clean, u, 25)),
        rate=binary(mass, clean),
        early=cat(by[:, 0], np.where(early, x, 50)),
        active=cat(by[:, 1], np.where(t["phase"][i] == 1, x, 50)),
        all=cat(edge, x),
        timing=cat(by, t["phase"][i] * 50 + np.where(x < 50, x, 0)),
        full=cat(p, t["code"][i, 0]),
        same_rate=cat(fixed, id),
        matchup=cat(both(unordered(fixed)) * sides, id),
        orientation=cat(both(unordered(base)) * cond, id),
        first_hit=cat(c.reshape(-1, 10, 5).sum(2), np.where(clean, V[e], 10)),
        assist=cat(p[:, 2, :, 2:4].sum(-1), np.where(clean & (end >= 2) & (end < 4), x, 50)),
        safe=cat(p[:, 2, :, 4], np.where(clean & (end == 4), x, 50)),
        finish=cat(p[:, 2, :, 4:].sum(-1), np.where(clean & (end >= 4), x, 50)),
        trade=cat(p[:, 2, :, 6], np.where(clean & (end == 6), x, 50)),
        trade_any=cat(p[:, :, :, 6].sum(1), np.where(end == 6, x, 50)),
        convert=cat(p[:, :, :, 2:].sum((1, 3)), np.where((end >= 2) & (end < 7), x, 50)),
        other=binary((c * peer).sum(1), clean & peer[r, e]),
        exposed=binary(marked.sum(1), clean & (K[e] == z["i"][i])),
        rank=(c.argmax(1) != e).astype(float),
        rank_both=(unordered(c).argmax(1) != u).astype(float),
        direction=(cond[r, u] - (x < 25)) ** 2,
        win=binary(win, z["frame"].win.to_numpy(float)[i]),
    )


def panels(z, t, i, recent):
    r = np.arange(len(i))
    clean = t["phase"][i] == 2
    e = t["edge"][i].clip(max=49)
    quiet = ~(recent[i, V[e]] | recent[i, K[e]])
    sight = (z["geom"][i, 1, V[e], K[e], 3] + z["geom"][i, 1, K[e], V[e], 3]) > 0
    cy = z["live"][i].reshape(-1, 2, 5).sum(2)
    return dict(
        all=r,
        first=first(z["r"][i], z["tick"][i], -r),
        tie=r[cy[:, 0] == cy[:, 1]],
        planted=r[z["plant"][i].astype(bool)],
        crowd=r[cy.min(1) >= 3],
        named=r[clean],
        quiet=r[clean & quiet],
        hidden=r[clean & ~sight],
    )


def compare(rows, d, z, t, i, s, pool, cases, recent):
    for scope, g in panels(z, t, i, recent).items():
        stat = bootstrap(d, z["r"][i[g]])
        for model, ref in cases:
            for task, v in pool[model].items():
                if (scope in ("named", "quiet", "hidden")) != (task in ("rank", "rank_both", "direction")):
                    continue
                if scope in ("first", "tie", "planted", "crowd") and task not in ("clean", "rate", "win"):
                    continue
                a = pool[ref][task][g]
                b = v[g]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        model=model,
                        ref=ref,
                        task=task,
                        n=len(g),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    recent, _ = contacts(z)
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        i, ref, _ = read(z, s, "meeting")
        for key in keys:
            i, p, w = read(z, s, key)
            pool[key] = scores(z, t, i, p, w, ref)
        for name in ("same_rate", "matchup", "orientation"):
            np.testing.assert_allclose(pool["meeting"][name], pool["meeting"]["clean"], atol=1.0e-7)
        compare(rows, d, z, t, i, s, pool, [("meeting", k) for k in keys[1:]], recent)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "variscitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean'").to_string(index=False))


if __name__ == "__main__":
    main()

"""Which living T reaches a site's approach band by +128 or +256?

Development-only, update at +16 after nonfatal damage and mutual survival.
Each candidate is one attacker-site pair with +16 route score in [.18,.6).
Use first sampled score >=.6 before planting, death or round end. No rows
dropped for future events. Distances use anonymous radar sites and nav routes
with straight line fallback. Reaching this band does not establish control.
Score equally by candidate within report, then report within round. Compare
rotated opponent pressure, previous angles, and movement/sight ablations.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import rays, rotate
from crocoitepulseally16 import at, degrees, development, e, events, g, m, plans, refresh, sample, wrap
from crocoitepulsenet16 import eligible
from seleniteview16 import approach


def prepare(d, z):
    use = eligible(z) & (z["plant"] > z["t"] + 16)
    q = np.flatnonzero(use)
    offsets = [-16, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256]
    x = np.concatenate([at(z, h)[q] for h in offsets])
    access = approach(
        d, dict(x=np.repeat(x[:, None], 2, axis=1), live=x[:, :, 5] > 0, r=np.tile(z["r"][q], len(offsets)))
    )
    access = access.reshape(len(offsets), len(q), 10, 2, 2)
    now = access[1, :, :, :, 0]
    a = at(z, 16)
    prev = at(z, -16)
    ix, u, s = np.where((now[:, :5] >= 0.18) & (now[:, :5] < 0.6))
    r = q[ix]
    assert (a[r, u, 5] > 0).all()
    # Only outcome construction uses post-update positions and deadlines.
    future = np.array(offsets[2:])
    crossing = (
        (access[2:, ix, u, s, 0] >= 0.6)
        & (z["plant"][r] > z["t"][r] + future[:, None])
        & (z["remaining"][r] >= future[:, None])
    )
    first = np.where(crossing, future[:, None], 999).min(0)
    y = (first[:, None] <= np.array([128, 256])).astype(float)
    enemy = now[ix, 5:, s]
    friends = now[ix, :5, s].copy()
    friends[np.arange(len(ix)), u] = 0
    own = now[ix, u, s]
    other = now[ix, u, 1 - s]
    live = a[:, :, 5] > 0
    i, j = z["i"][r], z["j"][r]
    count = events(z)
    base = np.c_[
        own,
        own**2,
        other,
        access[1, ix, u, s, 1],
        friends.max(1),
        friends.sum(1),
        enemy.max(1),
        enemy.sum(1),
        live[r, :5].sum(1),
        live[r, 5:].sum(1),
        a[r, u, 5],
        a[r, u, 6],
        a[r, u, 7],
        a[r, u, 8].clip(0, 30),
        a[r, u, 9],
        a[r, u, 14] > 0,
        u == i,
        u == j,
        i < 5,
        z["dmg"][r],
        (z["t"][r] + 16 - z["start"][r]) / 6400,
        count("take", -16, 16)[r, u],
        count("shot", -16, 16)[r, u],
        count("step", -16, 16)[r, u],
    ]
    progress = own - access[0, ix, u, s, 0]
    move = np.c_[
        progress,
        progress.clip(0),
        progress * own,
        other - access[0, ix, u, 1 - s, 0],
        np.linalg.norm(a[r, u, :3] - prev[r, u, :3], axis=1),
        np.abs(wrap(a[r, u, 3] - prev[r, u, 3])),
    ]
    clear = refresh(z)[:, 1]
    current = degrees(a)
    before = at(z, -1)
    peer = rotate(live)[r, 5:]

    def threat(p, ang, vis, opp):
        k = r[:, None]
        src = u[:, None]
        on = live[k, opp] & (p[k, opp, 5] > 0)
        line = vis[k, src, opp, 0] & on
        veil = vis[k, src, opp, 1] & on
        reach = np.exp(-np.linalg.norm(p[k, opp, :3] - p[k, src, :3], axis=2) / 850) * on
        fac = np.exp(-ang[k, src, opp] / 10) * on
        risk = np.exp(-ang[k, opp, src] / 10) * on
        active = risk * line * (p[k, opp, 14] <= 0)
        distance = np.c_[reach.max(1), reach.sum(1), fac.max(1), risk.max(1)]
        sight = np.c_[line.sum(1), veil.sum(1), (fac * line).max(1), active.max(1), (reach * line).max(1)]
        site = np.c_[(reach * enemy).max(1), (line * enemy).max(1), (active * enemy).max(1), (veil * enemy).max(1)]
        return distance, sight, site

    opponents = np.arange(5, 10)[None, :]
    dist, sight, pressure = threat(a, current, clear, opponents)
    old = threat(before, degrees(before), rays(z)[:, 2], opponents)
    # Preserve team totals and observer geometry, break the association
    # between the opponent's angle and their access to this specific site.
    wrong = threat(a, current, clear, peer)[2]
    arms = dict(
        base=base,
        full=np.c_[base, move, dist, sight, pressure],
        still=np.c_[base, dist, sight, pressure],
        blind=np.c_[base, move, dist],
        noenemy=np.c_[base, move],
        stale=np.column_stack([base, move, *old]),
        wrong=np.c_[base, move, dist, sight, wrong],
        nositepressure=np.c_[base, move, dist, sight],
    )
    return r, u, s, arms, y, first


def main():
    d, z = development()[0], sample()
    r, u, s, arms, y, first = prepare(d, z)
    print(len(r), y.sum(0), flush=True)
    n = len(z["r"])
    size = np.bincount(r, minlength=n)
    units = plans(z, size > 0)

    def aggregate(loss):
        return np.column_stack([np.bincount(r, weights=a, minlength=n) for a in loss.T]) / size.clip(1)[:, None]

    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        preds = {}
        for name, x in arms.items():
            if split != "strict" and name in ("base", "noenemy", "nositepressure"):
                continue
            assert np.isfinite(x).all()
            p = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                h, t = tr[r], te[r]
                a, st = m.transform(x, h)
                coef = np.column_stack([m.logistic(a, w[h], penalty=65) for w in y.T])
                p[t] = m.expit(st(x[t]) @ coef)
            preds[name] = p
        for scope, (rr, reduce) in units.items():
            err = {k: reduce(aggregate((p - y) ** 2)) for k, p in preds.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "entry",
                        split,
                        scope,
                        k + "_vs_full",
                        ["t128", "t256"],
                        v,
                        err["full"],
                    )
            if scope == "round":
                print(split, len(rr), {k: v.mean(0).round(6).tolist() for k, v in err.items()}, flush=True)
                for j, horizon in enumerate((128, 256)):
                    p = preds["full"][:, j]
                    b = dict(r=z["r"][r], t=z["t"][r])
                    for cut in (0.3, 0.5, 0.7):
                        sel = e.first_crossing(b, p, cut)
                        if not len(sel):
                            continue
                        hit = sel[y[sel, j] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design="full",
                                endpoint=f"t{horizon}",
                                cut=cut,
                                n=len(sel),
                                candidates=len(r),
                                eligible=len(rr),
                                hits=len(hit),
                                forecast=p[sel].mean(),
                                observed=y[sel, j].mean(),
                                lead=np.median(first[hit] - 16) / 64 if len(hit) else np.nan,
                            )
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapentry.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

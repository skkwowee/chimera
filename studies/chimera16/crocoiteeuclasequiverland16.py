"""Postplant nonlethal wounds with same-tick live health and bounded histories."""

import numpy as np
from crocoiteeuclasenorthnet16 import panel
from crocoiteeuclasepivotevent16 import OUT, north
from crocoiteeuclasepivotevent16 import store as pivot
from fuseclock16 import rounds


def store(k):
    return OUT / ("crocoiteeuclasequiver" + k + "-local.npz")


def collect(d, keep, n):
    with np.load(pivot("answer")) as a:
        base = {h: set(a[str(h)]) for h in (0, 16, 32)}
    valid = np.where(keep & (n["plant"] <= 768))[0]
    # Use the latest ordered preplant row as a fold key and stale baseline.
    indices = {n["r"][i]: i for i in valid[np.argsort(-n["plant"][valid])]}
    for h in base:
        for i in base[h]:
            indices[n["r"][i]] = i
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[np.argsort(ev[:, 0], kind="stable")]
    rows = []
    for r, start, bomb, x, e in rounds(d):
        if r not in indices:
            continue
        i = indices[r]
        assert start == n["t"][i] + n["plant"][i]
        records = ev[np.searchsorted(ev[:, 0], r) : np.searchsorted(ev[:, 0], r, "right")]
        t = records[:, 1] - start
        a, b, gun, kind, dmg = records[:, 2:].T
        attempt = np.flatnonzero(((x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)).any(1))
        stop = attempt[0] if len(attempt) else len(x) - 1
        foe = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1)
        hit = foe & (kind == 0) & (dmg > 0) & (t > 0) & (t < stop)
        kills = foe & (kind == 1) & (t > 0) & (t < len(x))
        times = np.unique(t[hit])
        for u in times:
            pairs = np.unique(records[hit & (t == u), 2:4], axis=0)
            if len(pairs) != 1:
                continue
            g, v = pairs[0]
            if min(x[u, g, 0], x[u, v, 0]) <= 0:
                continue
            damage = dmg[hit & (t == u)].sum()
            for lag in (0, 16, 32):
                now = u + lag
                if now >= stop or min(x[now, g, 0], x[now, v, 0]) <= 0:
                    continue
                first = (i in base[lag]) and (u == times[0])
                pose = x[np.maximum(now - np.array([32, 16, 8, 0]), 0)]
                cues = np.stack(
                    [
                        e[max(0, now - j - 15) : now - j + 1, :][:, :, [4, 6]].sum(0) if now >= j else np.zeros((10, 2))
                        for j in (16, 0)
                    ]
                )
                future = (t > now) & (t <= now + 128)
                death = kind == 1
                lost = np.full(10, 9999)
                np.minimum.at(lost, b[future & death & (b >= 0)], t[future & death & (b >= 0)] - now)
                follow = foe & (kind == 0) & (dmg > 0) & future
                direct = follow & (a == g) & (b == v)
                counter = follow & (a == v) & (b == g)
                helpv = follow & (a != v) & (b == g)
                helpg = follow & (a != g) & (b == v)

                def delay(m, t=t, now=now):
                    return np.min(t[m] - now, initial=9999)

                trade = False
                firstkill = delay(kills & future)
                if firstkill < 9999:
                    k = np.flatnonzero(kills & (t == now + firstkill))
                    if len(k) == 1:
                        trade = bool(
                            (kills & (t > now + firstkill) & (t <= now + firstkill + 128) & (b == a[k[0]])).any()
                        )
                rows.append(
                    dict(
                        i=i,
                        r=r,
                        tick=start + now,
                        now=now,
                        lag=lag,
                        first=first,
                        g=g,
                        v=v,
                        damage=damage,
                        delta=x[u - 1, v, 0] - x[u, v, 0],
                        pose=pose,
                        cues=cues,
                        bomb=bomb,
                        lost=lost,
                        trade=trade,
                        kill=firstkill,
                        follow=delay(direct),
                        counter=delay(counter),
                        aid=delay(helpv),
                        backup=delay(helpg),
                    )
                )
    out = {k: np.array([v[k] for v in rows]) for k in rows[0]}
    for h in base:
        sel = out["lag"] == h
        print(h, sel.sum(), len(np.unique(out["r"][sel])), out["first"][sel].sum(), len(base[h]))
        np.testing.assert_array_equal(np.sort(out["i"][sel & out["first"]]), sorted(base[h]))
    return out


def main():
    b, z, d, q, x, keep, site, plant = panel()
    with np.load(north("nav")) as a:
        n = dict(a)
    out = collect(d, keep, n)
    np.savez(store("land"), **out)


if __name__ == "__main__":
    main()

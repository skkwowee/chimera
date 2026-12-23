"""Probe screened risk rescaling and ablation controls on first boards."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import context
from crocoiteescrowvalue16 import distribution
from crocoitefrontfirst16 import earliest, integrate, score, units
from crocoitefrontten16 import FILE, OUT, development, g, sample
from crocoiterouteedge16 import FILE as EDGE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, i, j, q, w, y, live, view, has = [f[k] for k in ("s", "i", "j", "q", "w", "y", "live", "view", "has")]
        h = np.full_like(s, 32)
        x, pressure, win, _ = context(z, d, s, h, j)
        first = earliest(z, s, h, i, j, s >= 0)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        duel = (np.arange(10) == i[:, None]) | (np.arange(10) == j[:, None])
        role = duel[q, w]

        def pack(v):
            u = np.zeros(live.shape)
            u[q, w] = v
            return u

        balance = pack(y[:, 0]) @ np.where(np.arange(10) < 5, -1, 1) + 5
        lookup = np.full(live.shape, -1)
        lookup[q, w] = np.arange(len(q))
        plan = units(dict(r=ids), r, dict(first=first))
        slots = units(dict(r=ids), r[q], dict(hidden=~role & ~view[q, w].any(1) & first[q]))
        e = np.load(EDGE)
        ix = e["ix"]
        rev = lookup[q[ix], e["p"]]
        assert (rev >= 0).all() and (w[ix] == e["w"]).all() and (s[q[ix]] == e["s"]).all()

        def pool(ind, a):
            return np.bincount(ind, weights=a, minlength=len(w)).clip(0, 1)

        gun = pool(ix, e["y"][:, 8])
        np.testing.assert_array_equal(gun, pool(rev, e["y"][:, 7]))
        print(gun.sum(), y[:, 0].sum(), (gun > y[:, 0]).sum())
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            price, table = integrate(pressure, win, (tr[:, s], te[:, s]), balance, 11)
            slot = f[split + "_full"][:, 0]
            prob = dict(slot=slot)
            for mode in ("full", "none", "mute"):
                a = e[split + "_" + mode]
                victim = pool(ix, a[:, 8])
                killer = pool(rev, a[:, 7])
                prob[mode] = (victim + killer) / 2
                if mode == "full":
                    prob.update(
                        victim=victim,
                        killer=killer,
                        blend=(slot + prob[mode]) / 2,
                        others=np.where(role, slot, prob[mode]),
                        duel=np.where(role, prob[mode], slot),
                    )
            screened = ~view[q, w].any(1)
            mask = ~role & screened
            for v in (0, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5):
                prob[f"scale{v}"] = (slot * v).clip(0, 1)
            for name in ("others", "duel"):
                del prob[name]
            # Permute forecasts within the board without changing total hazard.
            for name, group in (("side", q * 2 + w // 5), ("board", q)):
                idx = np.flatnonzero(mask)
                assert (np.diff(group[idx]) >= 0).all()
                _, start, n = np.unique(group[idx], return_index=True, return_counts=True)
                other = idx[np.repeat(2 * start + n - 1, n) - np.arange(len(idx))]
                np.testing.assert_array_equal(group[idx], group[other])
                p = prob["full"].copy()
                p[idx] = p[other]
                prob[name] = p
            for name, a in prob.items():
                h = mask & first[q]
                rows.append(
                    dict(
                        panel="rate",
                        scope="hidden",
                        split=split,
                        design=name,
                        n=h.sum(),
                        forecast=a[h].mean(),
                        observed=y[h, 0].mean(),
                    )
                )
            score(
                rows,
                d,
                slots,
                split,
                "player",
                {k: ((v - y[:, 0]) ** 2)[:, None] for k, v in prob.items()},
                ["death"],
                "full",
            )
            pred = {k: (distribution(pack(np.where(mask, v, slot))) * table).sum(1) for k, v in prob.items()}
            np.testing.assert_allclose(pred["side"], pred["full"], atol=1e-7)
            score(
                rows, d, plan, split, "round", {k: ((a - win) ** 2)[:, None] for k, a in pred.items()}, ["win"], "full"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteroutescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Compare victim, killer and pooled mortality forecasts on the same boards."""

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
        intact = live.all(1)
        clock = (z["t"][s] + 32 - z["start"][s]) / 64
        base = dict(
            all=s >= 0, first=first, intact=first & intact, early=first & (clock <= 45), late=first & (clock > 45)
        )
        lookup = np.full(live.shape, -1)
        lookup[q, w] = np.arange(len(q))
        plan = units(dict(r=ids), r, base)
        slots = units(dict(r=ids), r[q], dict(all=q >= 0, others=~role, duel=role))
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
            for group, m in dict(hidden=~role & screened, open=~role & ~screened).items():
                prob[group] = np.where(m, prob["full"], slot)
            for mode in ("none", "mute", "blend", "victim", "killer"):
                prob["others_" + mode] = np.where(role, slot, prob[mode])
            score(
                rows,
                d,
                slots,
                split,
                "player",
                {k: np.c_[(v - gun) ** 2, (v - y[:, 0]) ** 2] for k, v in prob.items()},
                ["gun", "death"],
                "slot",
            )
            pred = {k: (distribution(pack(v)) * table).sum(1) for k, v in prob.items()}
            # Does the correction point toward the correct side?
            delta = pred["others"] - pred["slot"]
            pred["opposite"] = (pred["slot"] - delta).clip(0, 1)
            pred["pressure"] = price
            score(
                rows, d, plan, split, "round", {k: ((a - win) ** 2)[:, None] for k, a in pred.items()}, ["win"], "slot"
            )
            score(
                rows,
                d,
                plan,
                split,
                "control",
                {k: ((a - win) ** 2)[:, None] for k, a in pred.items() if k.startswith("others") or k == "opposite"},
                ["win"],
                "others",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiterouteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

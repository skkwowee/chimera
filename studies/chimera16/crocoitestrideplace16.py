"""Within-observer controls on the same clock. Contrast a hidden emitter
with an inactive opponent in a different direction. Observational only."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import board, degrees, k
from crocoitepivotscore16 import score, units
from crocoitestridelook16 import FILE, development, m, plans, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    s, h, x, live, rays = board(z)
    old = z["x"][s, np.searchsorted(z["off"], h - 8)]
    with np.load(FILE) as f:
        b, r, mask = plans(z, f)
        q, u, v, y, foot, gun, theta, dist = [f[k] for k in ("q", "u", "v", "y", "foot", "gun", "angle", "range")]
        vec = x[q, v, :3] - x[q, u, :3]
        vec = vec / dist[:, None].clip(1)
        speed = np.linalg.norm(x[q, v, :3] - old[q, v, :3], axis=1)

        # Freeze the same two endpoints and measure earlier rotation.
        def prior(lag):
            a = x.copy()
            a[:, :, 3:5] = z["x"][s, np.searchsorted(z["off"], h - lag), :, 3:5]
            return degrees(a)[q, u, v]

        pre = prior(16) - prior(8)
        shooter = z["i"][s[q]]
        victim = z["j"][s[q]]
        same = victim // 5 == u // 5
        extra = (v != shooter) & (v != victim)
        receiver = 100 * z["r"][s[q]].astype(np.int64) + u
        tick = receiver * 10**7 + z["t"][s[q]] + h[q]
        times = k.events()["take"]
        safe = np.searchsorted(times, tick - 32, "right") == np.searchsorted(times, tick, "right")
        source = (100 * z["r"][s[q]].astype(np.int64) + v) * 10**7 + z["t"][s[q]] + h[q]
        t = k.events()["shot"]
        fresh = np.searchsorted(t, source - 8, "right") == np.searchsorted(t, source - 40, "right")
        index = np.full((len(s), 10, 10), -1, dtype=int)
        index[q, u, v] = np.arange(len(q))
        for mode, emission in dict(shot=gun & ~foot).items():
            sel = np.flatnonzero(mask["quiet"] & emission)
            choices = index[q[sel], u[sel]]
            ds = np.abs(speed[sel, None] - speed[choices])
            dt = np.abs(theta[sel, None] - theta[choices])
            dr = np.abs(dist[sel, None] - dist[choices])
            dot = (vec[sel, None, :] * vec[choices]).sum(2)
            for tag, sm, am, rm in (("loose", 40, 40, 600), ("close", 12, 20, 350)):
                ok = (
                    (choices >= 0) & ~gun[choices] & ~foot[choices] & (dot < 0.8) & (ds <= sm) & (dt <= am) & (dr <= rm)
                )
                cost = np.where(ok, ds / 12 + dt / 20 + dr / 350, np.inf)
                best = choices[np.arange(len(sel)), cost.argmin(1)]
                a = sel[ok.any(1)]
                c = best[ok.any(1)]
                if not len(a):
                    continue
                np.testing.assert_array_equal(q[a], q[c])
                np.testing.assert_array_equal(u[a], u[c])
                steady = mask["steady"][a] & safe[a]
                plan = units(
                    b,
                    r[a],
                    dict(
                        shooter=v[a] == shooter[a],
                        unrelated=extra[a] & extra[c],
                        offduel=extra[a],
                        fresh=fresh[a],
                        safe=steady,
                        unhurt=safe[a],
                        victim_side=same[a],
                        opposite=~same[a],
                    ),
                )
                y = np.c_[y[:, :6], pre >= 6]
                cols = [0, 6]
                score(
                    rows,
                    d,
                    plan,
                    "observed",
                    mode + "_" + tag,
                    dict(emitter=y[a][:, cols].astype(float), other=y[c][:, cols].astype(float)),
                    ["turn", "prior_turn"],
                    "other",
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestrideplace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

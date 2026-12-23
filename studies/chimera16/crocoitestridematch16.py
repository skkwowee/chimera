"""Within-observer controls on the same clock. Contrast a hidden emitter
with an inactive opponent in a different direction. Observational only."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import board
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
        index = np.full((len(s), 10, 10), -1, dtype=int)
        index[q, u, v] = np.arange(len(q))
        for mode, emission in dict(step=foot & ~gun, shot=gun & ~foot).items():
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
                cols = [0, 1, 4]
                plan = units(b, r[a], dict(pairs=a >= 0, steady=mask["steady"][a]))
                score(
                    rows,
                    d,
                    plan,
                    "observed",
                    mode + "_" + tag,
                    dict(emitter=y[a][:, cols].astype(float), other=y[c][:, cols].astype(float)),
                    ["turn", "align", "link"],
                    "other",
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridematch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Do turns before a departure indicate which teammate will move?

Every living player moving <60 units in the previous second enters,
regardless of distance to a site. Keep the existing route, motion,
signals, equipment and teammate equipment as comparators. The extra
view features measure yaw and pitch changes at half-second resolution.
For assignment comparisons always supply the same team sums. Compare
to the next living teammate and the same player one second earlier.
Refit with test event, teams and map removed. Bootstrap whole events
and series on fixed predictions, using equal player opportunities.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from commitwave16 import binary, data, player
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from stagekit16 import kit, still


def views(g, h):
    a = h[g["r"], -5:, :, 3:5].astype(float)
    change = abs((np.diff(a, axis=1) + 180) % 360 - 180)

    def block(j):
        turn = change[:, j, :, 0]
        pitch = change[:, j, :, 1]
        older = change[:, j - 1, :, 0]
        z = np.stack(
            [
                np.log1p(turn) / 3,
                np.log1p(pitch) / 3,
                np.log1p(older) / 3,
                (turn > 30),
                (turn < 1) & (pitch < 1),
                abs(a[:, j, :, 1]) / 45,
                (turn > 15) & (older < 5),
                (change[:, j - 1, :, 1] + pitch > 10),
                np.cos(np.deg2rad(a[:, j, :, 1])),
            ],
            2,
        )
        return z * g["live"][..., None]

    return block(-1), block(-3)


def inputs(g, h, s, side):
    u, v, _, forms = player(g, side)
    eligible = s[u, v]
    i, j = u[eligible], v[eligible]
    item, _ = kit(g)
    turn, old = views(g, h)

    def team(z):
        return z.reshape(len(s), 2, 5, -1).sum(2)[i, side]

    motion = forms["full"][eligible].astype(float)
    gear = np.c_[motion, team(item), item[i, j]]
    context = np.c_[gear, team(turn)]
    forms = dict(
        motion=motion,
        gear=gear,
        team=context,
        full=np.c_[context, turn[i, j]],
        peer=np.c_[context, turn[i, g["peer"][i, j]]],
        lag=np.c_[context, old[i, j]],
    )
    return i, j, forms


def read():
    with np.load(OUT / "startgrid-local.npz") as f:
        return dict(f)


def study(d, h, n, g, t, z, side):
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    np.testing.assert_array_equal(z["slow"], still(g))
    i, j, x = inputs(g, h, z["slow"], side)
    y = z["early"][i, j]
    bank = {k: np.zeros(len(i)) for k in x}
    seen = np.zeros(len(y), bool)
    for num, (a, b) in enumerate(partners(d, r, n, "both", True)):
        tr, te = a[i], b[i]
        if not te.any():
            continue
        assert not seen[te].any()
        seen[te] = True
        for name, v in x.items():
            bank[name][te] = binary(v[tr], y[tr], v[te])
        if num % 20 == 0:
            print(side, num, flush=True)
    assert seen.all()
    np.savez(OUT / f"startfocus-{side}-local.npz", i=i, j=j, y=y, **bank)
    turn = views(g, h)[0][i, j]
    item = kit(g)[0][i, j]
    masks = dict(
        all=i >= 0,
        core=r[i] < n,
        extra=r[i] >= n,
        linked=z["ok"][i],
        turn=turn[:, 3] > 0,
        sharp=turn[:, 6] > 0,
        still=g["stride"][i, -2:, j].sum(1) * 125 < 10,
        drew=item[:, 5],
        lost=item[:, 8:].any(1),
    )
    rows = []
    for scope, mask in masks.items():
        f = d.iloc[r[i[mask]]]
        w = np.ones(len(f)) / len(f)
        truth = y[mask]
        for lhs, rhs in [
            ("gear", "motion"),
            ("full", "motion"),
            ("full", "gear"),
            ("full", "team"),
            ("full", "peer"),
            ("full", "lag"),
        ]:
            p, q = bank[lhs][mask], bank[rhs][mask]
            loss = (p - truth) ** 2
            v = (q - truth) ** 2 - loss
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    scope=scope,
                    model=lhs,
                    ref=rhs,
                    n=len(f),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    forecast=p.mean(),
                    baseline=q.mean(),
                    brier=loss.mean(),
                    gain=v.mean(),
                    **compare(f, v, w),
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    z = read()
    rows = [row for s in (0, 1) for row in study(d, h, n, g, t, z, s)]
    pd.DataFrame(rows).to_csv(OUT / "startfocus.csv", index=False)


if __name__ == "__main__":
    main()

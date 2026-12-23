"""Did someone take the old line? Fixed point vs frozen orientation and
rotated bearings. Blocked or pre-covered lines are excluded at both ends."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT, at, degrees, development, events, sample, score, units
from crocoitereliefmap16 import FILE, TIMES, angles, eye, forward


def geometry(z):
    with np.load(FILE) as f:
        r, u, ally, point, length, ok = [f[k] for k in ("r", "u", "ally", "point", "length", "ok")]
    np.testing.assert_array_equal(ally[:, 0], u)
    x = at(z, 0)
    np.testing.assert_array_equal(np.where((x[:, :, 5] > 0) & (x[:, :, 14] <= 0)), (r, u))
    old = forward(x[r[:, None], ally])
    real = np.full(ok.shape, 180, "f")
    frozen = real.copy()
    for ti, h in enumerate(TIMES):
        pose = at(z, h)[r[:, None], ally]
        good = ok[:, :, ti] & (pose[:, None, :, 14] <= 0)
        for j in range(5):
            delta = point[:, j, None] - eye(pose)
            real[:, j, ti] = np.where(good[:, j], angles(delta, forward(pose)), 180)
            frozen[:, j, ti] = np.where(good[:, j], angles(delta, old), 180)
    return r, u, ally, point, length, real, frozen


def main():
    z = sample()
    d = development()[0]
    count = events(z)
    r, u, ally, point, length, real, frozen = geometry(z)
    rows = []
    ids, rid = np.unique(z["r"][r], return_inverse=True)
    prev = at(z, -16)[r, u]
    quiet = count("shot", -17, 0)[r, u] == 0
    steady = angles(point[:, 0] - eye(prev), forward(prev)) <= 8
    turn = angles(forward(at(z, 0)[r, u]), forward(at(z, 32)[r, u]))
    source = z["i"][r]
    toward = (
        (degrees(at(z, 0))[r, u, source] - degrees(at(z, 32))[r, u, source] >= 15)
        & (at(z, 32)[r, source, 5] > 0)
        & (source // 5 != u // 5)
    )
    common = quiet & steady & (turn >= 20) & (real[:, 0, 3, 0] >= 20) & (prev[:, 14] <= 0)
    end = np.minimum(128, np.minimum(z["remaining"], z["plant"] - z["t"] - 1))
    y = np.column_stack(
        [count(k, 32, np.maximum(32, end[:, None]))[r, u] > 0 for k in ("take", "give", "dead", "kill")]
        + [d.win.to_numpy()[z["r"][r]] == (u < 5)]
    )
    for cut in (10, 15):
        align = real[:, :, :, 1:] <= cut
        fixed = frozen[:, :, :, 1:] <= cut
        valid = (length >= 200) & (real[:, :, 0, 0] < 180) & (real[:, :, 3, 0] < 180) & ~align[:, :, 0].any(2)
        eligible = common & valid[:, 0]

        def outcomes(a):
            return np.stack([a[:, :, 3].any(2), (a[:, :, 2] & a[:, :, 3]).any(2), (a[:, :, 3] & a[:, :, 4]).any(2)], 2)

        a, b = outcomes(align), outcomes(fixed)
        for j, name in enumerate(("center", "left", "right", "near", "far")):
            mask = eligible & valid[:, j]
            plan = units(dict(r=ids), rid, dict(all=mask, toward=mask & toward, other=mask & ~toward))
            values = dict(real=a[:, 0].astype(float), frozen=b[:, 0].astype(float))
            if j:
                values.update(side=a[:, j].astype(float), sidefixed=b[:, j].astype(float))
            score(
                rows,
                d,
                plan,
                "observed",
                name + str(cut),
                values,
                ["now", "sustained", "persists"],
                "frozen" if not j else "side",
            )
        for name, sel in dict(
            all=eligible, toward=eligible & toward, covered=eligible & a[:, 0, 0], open=eligible & ~a[:, 0, 0]
        ).items():
            n = np.flatnonzero(sel)
            first = n[np.unique(rid[n], return_index=True)[1]]
            rows.append(
                dict(
                    panel="first",
                    scope=name,
                    cut=cut,
                    n=len(first),
                    possible=len(ids),
                    cover=a[first, 0, 0].sum(),
                    fixed=b[first, 0, 0].sum(),
                    held=a[first, 0, 2].sum(),
                    **dict(zip(["take", "give", "dead", "kill", "win"], y[first].sum(0), strict=True)),
                )
            )
            if cut == 10 and name == "all":
                for stays in (True, False):
                    for i in first[a[first, 0, 0] & ~b[first, 0, 0] & (a[first, 0, 2] == stays)][:2]:
                        print(
                            d.iloc[z["r"][r[i]]][["demo", "round"]].tolist(),
                            z["t"][r[i]],
                            u[i],
                            ally[i, 1:][align[i, 0, 3]],
                            turn[i],
                            real[i, 0, 3],
                            stays,
                            y[i],
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefhold.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

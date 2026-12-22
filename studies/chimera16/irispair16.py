"""Iris. Who survives among the two most likely to exchange damage?

Choose one opposing pair per kill using held Gentian first-damage
probabilities, the geometric mean of the two directional nominations.
Forecast neither death, T death only, CT death only, or both deaths.
Use every cause of death by two seconds, including other sources.
Strict primary compares Cross against independence at its exact same
player marginals. Transfer swaps the dependence strength for that of
another live pair, rescaled to preserve the same two marginals. With
only two players left this is the identity. No refitting on test games.
"""

import numpy as np
import pandas as pd
from dahliabank16 import REV, K, V
from gapfresh16 import rotate
from gentianscore16 import read as held
from heatherscore16 import OUT, SPLITS, STATES, bootstrap, brier, development, first, load
from irisscore16 import read

LEFT = V[:25]
RIGHT = K[:25]
JOINT = STATES[:, LEFT] * STATES[:, RIGHT]


def pick(z, s, i):
    ids, h = held(z, s, "direct")
    np.testing.assert_array_equal(ids, i)
    b = np.arange(len(i))
    votes = h["role"].sum(2).reshape(-1, 50)
    score = np.sqrt(votes * votes[:, REV])
    top = score[:, :25].argmax(1)
    a, c = LEFT[top], RIGHT[top]
    assert (score[b, top] > 0).all() and (a < 5).all() and (c >= 5).all()
    assert z["live"][i, a].all() and z["live"][i, c].all()
    return a, c, score[b, top]


def support(z, i, a, c):
    # A third person's line to either nominated opponent.
    line = z["geom"][i, 1, :, :, 3] > 0
    b = np.arange(len(i))
    live = z["live"][i]
    slot = np.arange(10)[None, :]
    other = (slot != a[:, None]) & (slot != c[:, None]) & live
    cover = other & np.where(slot < 5, line[b, :, c], line[b, :, a])
    shot = z["packets"][i, :, :, 0].any(2)
    direct = line[b, a, c] | line[b, c, a]
    heard = z["packet"][i, a].any((1, 2, 3)) | z["packet"][i, c].any((1, 2, 3))
    return direct, cover, shot, heard


def distribution(p, a, c, rotate_to):
    risk = p["dist"] @ STATES
    x, y = risk[:, LEFT], risk[:, RIGHT]
    actual = p["dist"] @ JOINT
    independent = x * y
    up = np.minimum(x, y) - independent
    down = independent - np.maximum(0, x + y - 1)
    gap = actual - independent
    coef = (gap / np.where(gap >= 0, up, down).clip(1.0e-13)).clip(-1, 1)
    b = np.arange(len(a))
    j = 5 * a + c % 5
    k = 5 * rotate_to[b, a] + rotate_to[b, c] % 5
    shift = coef[b, k]
    new = independent[b, j] + shift * np.where(shift >= 0, up[b, j], down[b, j])

    def law(q):
        l, r = x[b, j], y[b, j]
        u = np.column_stack([1 - l - r + q, l - q, r - q, q])
        assert (u >= -1.0e-10).all()
        np.testing.assert_allclose(u.sum(1), 1)
        np.testing.assert_allclose(u[:, 1] + u[:, 3], l, atol=1.0e-12)
        np.testing.assert_allclose(u[:, 2] + u[:, 3], r, atol=1.0e-12)
        return u

    return law(actual[b, j]), law(independent[b, j]), law(new)


def main():
    z, v = load()
    d = development()[0]
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "cross")
        a, c, strength = pick(z, s, i)
        direct, cover, shot, cue = support(z, i, a, c)
        n = len(i)
        b = np.arange(n)
        r = z["r"][i]
        y = (z["lost"][i, a] <= 128).astype(int) + 2 * (z["lost"][i, c] <= 128)
        rot = rotate(z["live"][i])
        cross, flat, wrong = distribution(p, a, c, rot)
        pool = dict(product=flat, transfer=wrong)
        for key in ("graph", "lane", "partner", "sequence"):
            pool[key] = distribution(read(z, s, key)[1], a, c, rot)[0]
        other = cover.any(1)
        fires = (shot & cover).any(1)
        active = shot[b, a] | shot[b, c]
        many = z["live"][i].sum(1) > 2
        groups = dict(
            all=b,
            first=b[first(r, z["tick"][i], -i)],
            visible=b[direct],
            hidden=b[~direct],
            cue_only=b[~direct & cue],
            open=b[direct & ~other],
            help=b[direct & other],
            third=b[other],
            support_fired=b[fires],
            contested=b[many],
            alone=b[~many],
            high=b[strength >= 0.5],
            shot=b[active],
        )
        for group, t in groups.items():
            if len(t) < 30:
                continue
            stats = bootstrap(d, r[t])
            for ref, q in pool.items():
                score = brier(cross[t], y[t])
                base = brier(q[t], y[t])
                rows.append(
                    dict(
                        split=s,
                        scope=group,
                        ref=ref,
                        n=len(t),
                        score=score.mean(),
                        base=base.mean(),
                        **stats(base - score),
                        both_obs=(y[t] == 3).mean(),
                        both=cross[t, 3].mean(),
                        both_ref=q[t, 3].mean(),
                        exclusive_obs=np.isin(y[t], [1, 2]).mean(),
                        exclusive=cross[t, 1:3].sum(1).mean(),
                        exclusive_ref=q[t, 1:3].sum(1).mean(),
                        support=other[t].mean(),
                        pair_strength=strength[t].mean(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "irispair.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and ref=="product"').to_string(index=False))


if __name__ == "__main__":
    main()

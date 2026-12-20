"""An exact split of lagged opening geometry into concentration and overlap.

Each direction produces a 5 x 5 nonnegative table, indexed by T then CT.
The normalized table is a mixture of two separately normalized tables.
Center their marginals at uniform mass over living players. Squaring gives
two within-direction terms and a cross term that tracks shared player IDs.
Score with the same out-of-series folds as gapdefend16. Development only.
"""

import numpy as np
from competition16 import degrees
from gapdefend16 import evaluate
from gaprefit16 import OUT, design, development


def tables(history):
    x = history[:, -1].copy()
    x[:, :, 3:5] = history[:, -2, :, 3:5]
    live = x[:, :, 5] > 0
    assert (history[:, -2, :, 5][live] > 0).all()
    count = live.reshape(-1, 2, 5).sum(2)
    assert count.min() >= 2
    near = np.exp(-np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3) / 800)
    near = near.astype(float) * (live[:, :5, None] & live[:, None, 5:])
    aim = np.exp(-degrees(x) / 15).astype(float)

    return live, count, near, near * aim[:, :5, 5:], near * aim[:, 5:, :5].transpose(0, 2, 1)


def components(history):
    live, count, _, forward, reverse = tables(history)

    def center(a):
        mass = a.sum((1, 2))
        assert (mass > 0).all()
        p = a / mass[:, None, None]
        t = p.sum(2) - live[:, :5] / count[:, :1]
        c = p.sum(1) - live[:, 5:] / count[:, 1:]
        return mass, t, c, (t**2).sum(1) - (c**2).sum(1)

    a, ut, uc, ta = center(forward)
    b, vt, vc, ca = center(reverse)
    alpha = a / (a + b)
    wt = alpha**2 * ta
    wc = (1 - alpha) ** 2 * ca
    within = wt + wc
    cross_t = 2 * alpha * (1 - alpha) * (ut * vt).sum(1)
    cross_c = 2 * alpha * (1 - alpha) * (uc * vc).sum(1)
    cross = cross_t - cross_c
    mixed = within + cross
    # Expected cross term after reassigning the reverse table's player
    # marginals over all non-identity cyclic shifts within each living side.
    # For a centered vector, the mean other entry is -own / (count - 1).
    shifted = within - cross_t / (count[:, 0] - 1) + cross_c / (count[:, 1] - 1)
    dot = (ut * vt).sum(1) - (uc * vc).sum(1)
    balanced = 0.25 * (ta + ca + 2 * dot)
    gap = alpha - 0.5
    linear = gap * (ta - ca)
    quadratic = gap**2 * (ta + ca - 2 * dot)
    np.testing.assert_allclose(balanced + linear + quadratic, mixed, atol=1e-12)
    return dict(
        mixed=mixed,
        within=within,
        weighted_T=wt,
        weighted_CT=wc,
        cross=cross,
        cross_T=cross_t,
        cross_CT=cross_c,
        shifted=shifted,
        balanced=balanced,
        T_mass_share=alpha,
        linear=linear,
        quadratic=quadratic,
        separate_terms=np.c_[within, cross],
        separate_directions=np.c_[wt, wc, cross_t, cross_c],
        separate_mass=np.c_[balanced, linear, quadratic],
    )


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r = r[ix]
    signals = components(development()[1][r])
    np.testing.assert_allclose(signals["mixed"], bank["lag1"][ix], atol=1e-7)
    out = evaluate(d, n, r, state[ix], signals)
    out.to_csv(OUT / "gapcross.csv", index=False)
    print(out.query("archive=='expanded'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

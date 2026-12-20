"""Distinguish reciprocal pairs from two attackers sharing a defender.

Draw a T->CT edge and, separately, a CT->T edge from normalized aim tables.
Their shared CT mass includes a repeated T-CT pair and triads (different Ts).
Subtract expected coincidence after shuffling CT identities, holding T fixed.
Retain the original weighting of the two directions except in controls.
"""

import numpy as np
from gapcross16 import components, tables
from gapdefend16 import evaluate
from gaprefit16 import OUT, design, development


def triads(history):
    live, count, near, a, b = tables(history)
    ct = count[:, 1]

    def norm(x):
        return x / x.sum(axis=(1, 2), keepdims=True)

    u, v, pos = map(norm, [a, b, near])
    alpha = a.sum((1, 2)) / (a + b).sum((1, 2))
    weight = 2 * alpha * (1 - alpha)

    def shared(x, y):
        return (x.sum(1) * y.sum(1)).sum(1) - 1 / ct

    both = shared(u, v)
    repeated = (u * v).sum((1, 2))
    same_t = (u.sum(2) * v.sum(2)).sum(1)
    reciprocal = repeated - same_t / ct
    separate = (both + 1 / ct - repeated) - (1 - same_t) / ct
    np.testing.assert_allclose(reciprocal + separate, both, atol=1e-14)
    cross = weight * both
    full = components(history)
    np.testing.assert_allclose(cross, full["cross_CT"], atol=1e-14)
    # Factor out what each side would receive from distance alone.
    t_only = shared(u, pos)
    ct_only = shared(pos, v)
    spatial = shared(pos, pos)
    interaction = ((u - pos).sum(1) * (v - pos).sum(1)).sum(1)
    np.testing.assert_allclose(spatial + (t_only - spatial) + (ct_only - spatial) + interaction, both, atol=1e-14)
    # How much depends on the most-loaded CT versus all the others?
    load = (u.sum(1) - live[:, 5:] / ct[:, None]) * (v.sum(1) - live[:, 5:] / ct[:, None])
    largest = weight * load.max(1)
    return dict(
        mixed=full["mixed"],
        cross_CT=cross,
        repeated=weight * reciprocal,
        distinct=weight * separate,
        two_terms=np.c_[weight * reciprocal, weight * separate],
        largest_CT=largest,
        remaining_CT=cross - largest,
        equal_directions=both,
        distance=spatial,
        T_facing=t_only,
        CT_facing=ct_only,
        additive=t_only + ct_only - spatial,
        interaction=interaction,
        interaction_weighted=weight * interaction,
        joint=np.c_[spatial, t_only - spatial, ct_only - spatial, interaction],
    )


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r = r[ix]
    signals = triads(development()[1][r])
    np.testing.assert_allclose(signals["mixed"], bank["lag1"][ix], atol=1e-7)
    out = evaluate(d, n, r, state[ix], signals)
    out.to_csv(OUT / "gaptriad.csv", index=False)
    print(out.query("archive=='expanded' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

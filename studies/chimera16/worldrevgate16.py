"""Separate kill occurrence from conditional attacker, victim and trade time. Development only."""

from functools import partial

import numpy as np
from worldrevaccess16 import build, main, study
from worldrevenge16 import fit, joint


def compare(
    z,
    split,
    masks,
    ids,
    full,
    u,
    slot,
    first,
    labels,
    truth,
    lag,
    y,
    design,
    p,
    report,
    calls,
    *,
    experiment=None,
    supervision=None,
):
    n = len(y)
    rev = labels[u, slot] == 1
    late = (truth == 1) & (lag >= 32)
    target = np.where(late, first + 100, np.where(first == 100, 200, first))
    active = target != 200
    assert active.sum() == 592
    expanded = np.vstack([np.c_[z, np.zeros_like(z)], np.c_[z[rev], z[rev]]])
    rows = np.r_[u, u[rev]]
    index = np.r_[slot, slot[rev] + 100]
    direct = joint(expanded, rows, index, target, masks, slots=200)
    choice = joint(expanded, rows, index, target, masks, slots=200, conditional=True)
    assert (choice[:, 200] == 0).all()
    occ = 1 - direct[:, 200]
    normalized = direct[:, :200] / occ[:, None]
    maximum = np.zeros((n, z.shape[1]))
    total = np.zeros_like(maximum)
    np.maximum.at(maximum, u, z)
    np.add.at(total, u, z)
    mean = total / np.bincount(u)[:, None]
    gate = fit(np.c_[maximum, mean[:, 1:]], active.astype(float), None, ids, masks=masks)

    def combine(prob, q):
        out = np.c_[prob[:, None] * q, 1 - prob]
        np.testing.assert_allclose(out.sum(1), 1)
        assert (out >= 0).all()
        return out

    np.testing.assert_allclose(combine(occ, normalized), direct, atol=1e-12)
    forecasts = dict(
        direct=direct,
        gate=combine(gate, normalized),
        choice=combine(occ, choice[:, :200]),
        both=combine(gate, choice[:, :200]),
    )
    pairs = [("gate", "direct"), ("choice", "direct"), ("both", "direct"), ("both", "gate"), ("both", "choice")]
    if experiment is not None:
        forecasts, pairs = experiment(z, u, active, masks, forecasts, normalized, combine)
    if supervision is not None:
        forecasts, pairs = supervision(expanded, rows, index, target, labels, masks, direct)
    study(
        dict.fromkeys(forecasts),
        split,
        masks,
        ids,
        full,
        u,
        slot,
        first,
        labels,
        truth,
        lag,
        y,
        design,
        p,
        report,
        calls,
        comparisons=pairs,
        detail=True,
        forecasts=forecasts,
    )
    actual = np.eye(201)[target]

    def collapse(x):
        return x[:, :100] + x[:, 100:200]

    def conditional(x):
        return collapse(x) / (1 - x[:, 200, None])

    for a, b in pairs:

        def loss(x):
            return ((conditional(x) - collapse(actual)) ** 2).sum(1)

        report("pair_given_kill", a, b, loss(forecasts[a]), loss(forecasts[b]), subset=active)

        def overall(x):
            return ((collapse(x) - collapse(actual)) ** 2).sum(1) + (x[:, 200] - actual[:, 200]) ** 2

        report("pair", a, b, overall(forecasts[a]), overall(forecasts[b]))


if __name__ == "__main__":
    main(prepare=partial(build, extension=compare), quarter=True, prefix="worldrevgate16")

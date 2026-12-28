"""Separate pooled resources, geometry, and alignment in 5v4s. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldallychoice16 import assign, compare, evaluate, main, study


def audit(rows, calls, t, ix, k, q, team, enemy, full, d, r, use, split, train, fold, model, truth, win, rich):
    opener = t["now"][ix][q, k]
    core = np.c_[np.ones(len(q)), k < 5, t["clock"][ix] / 100, opener[:, 5] / 100, opener[:, 7] / 4500]

    def pool(x):
        return np.c_[x.mean((1, 2)), x.max((1, 2))]

    assert full.shape[3] == 13
    swapped = np.roll(full, 1, axis=2)
    altered = np.concatenate([np.roll(full[:, :, :, :5], 1, axis=2), full[:, :, :, 5:]], 3)
    np.testing.assert_allclose(pool(full), pool(swapped), atol=1e-6)
    np.testing.assert_allclose(pool(full), pool(altered), atol=1e-6)

    def totals(x):
        return x[:, :, [5, 6, 7]].sum(1) / np.array([100, 100, 4500])

    own = totals(np.concatenate([team, opener[:, None]], 1))
    foe = totals(enemy)
    economy = np.c_[core, own, foe]

    def interaction(x):
        gap = x[:, :, :, :3]
        threat = x[:, :, :, 6] + x[:, :, :, 9] + x[:, :, :, 10] + x[:, :, :, 11] + x[:, :, :, 12]
        return (gap * threat[:, :, :, None]).sum((1, 2)) / threat.sum((1, 2)).clip(0.01)[:, None]

    np.testing.assert_allclose(interaction(full), interaction(swapped), atol=1e-6)
    changed = np.abs(interaction(full) - interaction(altered)).max(1) > 1e-6
    assert changed[use].any()
    compact = np.c_[core, pool(full)]
    bank = dict(
        core=core,
        economy=economy,
        relative=np.c_[core, own - foe],
        resource=np.c_[core, pool(full[:, :, :, :3])],
        gear=np.c_[core, pool(full[:, :, :, :5])],
        range=np.c_[core, pool(full[:, :, :, :7])],
        sight=np.c_[core, pool(full[:, :, :, :11])],
        compact=compact,
        aligned=np.c_[compact, interaction(full)],
        wrong=np.c_[compact, interaction(altered)],
        geometry=np.c_[core, pool(full[:, :, :, 5:])],
        mean=np.c_[core, full.mean((1, 2))],
    )
    target = 0.998 * win + 0.001
    scores = {}
    for name, z in bank.items():
        baseline = expit((z * model(z, target, q)[fold]).sum(1))
        co = model(np.c_[z, truth.sum(2)], target, q)[fold]
        raw = (z * co[:, :-4]).sum(1)
        delta = expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]
        p = expit(raw) + (delta * rich.sum(2)).sum(1)
        scores[name] = np.c_[(baseline - win) ** 2, (p - win) ** 2]
        for arm, pred in [("direct", baseline), ("integrated", p)]:
            for bucket in range(5):
                take = use & (np.floor(pred * 5) == bucket)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        arm=arm,
                        bucket=bucket,
                        reads=take.sum(),
                        wins=win[take].sum(),
                        expected=pred[take].sum(),
                        changed=changed[take].sum(),
                    )
                )
    tests = [("compact", name) for name in bank if name != "compact"] + [
        ("aligned", "wrong"),
        ("resource", "core"),
        ("gear", "resource"),
        ("range", "gear"),
        ("sight", "range"),
        ("economy", "core"),
    ]
    compare(rows, d, r, use, 64, "features", split, scores, tests, ["direct", "integrated"])
    compare(
        rows,
        d,
        r,
        use,
        64,
        "roles",
        split,
        {key + arm: val[:, i : i + 1] for key, val in scores.items() for i, arm in enumerate(["Direct", "Integrated"])},
        [(key + "Integrated", key + "Direct") for key in bank],
        ["winner"],
    )
    print(split, rows[-5], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study, analysis=partial(evaluate, extension=partial(assign, extension=audit)), prefix="worldpoolaudit16"
        )
    )

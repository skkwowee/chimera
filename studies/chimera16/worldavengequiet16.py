"""Is exposed health predictive without recent damage between survivors? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldavengeexposure16 import OUT, compare, experiment, exposure, run


def audit(rows, split, meta, g, use, mat, real, wrong, features, model, stock_only, *, u, v, now, total):
    dmg = mat[:, 13:17].any(1)
    active = total(dmg) > 0
    live = now[:, :, 5] > 0
    count = live.reshape(len(g), 2, 5).sum(2)
    n = count[u, v // 5]
    peer = rotate(live)
    choices = [peer[u, v]]
    for _ in range(3):
        choices.append(peer[u, choices[-1]])
    choices = np.stack(choices)
    rng = np.random.default_rng(20261228)
    offset = rng.integers(0, 12, size=count.shape)[u, v // 5]
    threat = mat[:, 10]

    def compact(cue, inventory):
        return features(cue, inventory)[:, [0, 1, 2, 3, 6]]

    x = compact(threat, real)
    silent = compact(threat * (~dmg), real)
    np.testing.assert_array_equal(x[~active], silent[~active])
    rotations = []
    for i in range(12):
        alt = choices[(offset + i) % np.maximum(1, n - 1), np.arange(len(u))]
        assert ((alt != v) == (n > 1)).all() and (alt // 5 == v // 5).all()
        np.testing.assert_array_equal(np.sort(10 * u + alt), np.sort(10 * u + v))
        modified = real.copy()
        modified[:, 0] = now[u, alt, 5].astype(float) / 100
        a = compact(threat, modified)
        np.testing.assert_array_equal(a[:, :4], x[:, :4])
        rotations.append(a)
    # Every other teammate gets equal weight for each exposed player.
    expected = features(threat / np.maximum(n - 1, 1), real)[:, 6]
    np.testing.assert_allclose(np.mean(rotations, axis=0)[:, 4], -expected, atol=1e-10)
    for strength in [10, 30, 90]:
        full = model(x, strength)
        scores = dict(
            stock=stock_only,
            aligned=full(x),
            team=model(x[:, :4], strength)(x[:, :4]),
            masked=model(silent, strength)(silent),
            maskedTeam=model(silent[:, :4], strength)(silent[:, :4]),
            single=full(compact(threat, wrong)),
            rotated=np.mean([full(r) for r in rotations], axis=0),
            refit=np.mean([model(r, strength)(r) for r in rotations], axis=0),
        )
        tests = [("aligned", key) for key in ["stock", "team", "single", "rotated", "refit", "masked"]] + [
            ("masked", "maskedTeam")
        ]
        for scope, sel in [("all", use), ("quiet", use & ~active), ("hit", use & active)]:
            compare(rows, meta, g, sel, 16, f"{scope}{strength}", split, scores, tests, ["winner"])
    print(split, "quiet", sum(use & ~active), "hit", sum(use & active), flush=True)


def test(rows, split, meta, g, use, u, s, v, sign, now, target, fresh, mat, total, state, pen, value, loss, winners):
    exposure(
        rows,
        split,
        meta,
        g,
        use,
        u,
        s,
        v,
        sign,
        now,
        target,
        fresh,
        mat,
        total,
        state,
        pen,
        value,
        loss,
        winners,
        extension=partial(audit, u=u, v=v, now=now, total=total),
    )


if __name__ == "__main__":
    rows = []
    run(partial(experiment, cache={}, rows=rows, audit=[], extension=test), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengequiet16_scores.csv", index=False, float_format="%.10f")

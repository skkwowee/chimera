"""Price the specific next casualty at +16 while holding team kill probabilities fixed. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengerace16 import OUT, compare, experiment, rotate, run


def victim(rows, split, meta, g, use, u, s, v, sign, now, target, fresh, mat, total, state, pen, value, loss, winners):
    group = 10 * u + s
    swap = rotate(group)
    np.testing.assert_array_equal(group, group[swap])
    assert (v[swap] // 5 == v // 5).all()

    def by_shooter(x):
        return np.bincount(group, x)[group]

    count = by_shooter(np.ones(len(u)))
    uniform = by_shooter(fresh) / count
    for p in (uniform, fresh[swap]):
        np.testing.assert_allclose(by_shooter(p), by_shooter(fresh), atol=1e-10)
    inventory = now[u, v, 5:8] / np.array([100.0, 100.0, 4500.0])
    mean = np.column_stack([by_shooter(a) / count for a in inventory.T])
    relative = inventory - mean
    np.testing.assert_allclose(relative[count == 1], 0, atol=1e-10)
    flags = sign[:, None] * np.c_[np.ones(len(u)), count == 1, 1 / count, mean, relative]
    # Each victim appears once per living opponent. Use each live inventory once.
    mult = np.bincount(10 * u + v)[10 * u + v]
    stock = np.column_stack([total(sign * col / mult) for col in inventory[:, 1:].T])
    exposure = np.column_stack([total(mat[:, 10] * col) for col in flags.T])

    def evaluate(scope, x):
        def train(design):
            return value(design, pen=torch.cat([pen, pen.new_full((design.shape[1] - len(pen),), 30)]))

        def model(cols):
            terms = flags[:, cols]
            observed = np.column_stack([total(target * col) for col in terms.T])
            co = train(np.c_[x, observed])
            raw = (x * co[:, : x.shape[1]]).sum(1)
            quiet = expit(raw)
            shift = expit(raw[u] + (co[u, x.shape[1] :] * terms).sum(1)) - quiet[u]
            return lambda p: loss(quiet + total(p * shift))

        all_players = model(list(range(9)))
        team = model(list(range(6)))
        np.testing.assert_allclose(team(fresh), team(fresh[swap]), atol=1e-10)
        results = dict(
            original=winners["direct"],
            previous=winners["fresh"],
            direct=loss(expit((x * train(x)).sum(1))),
            side=model([0])(fresh),
            size=model([0, 1, 2])(fresh),
            team=team(fresh),
            health=model([0, 1, 2, 3, 6])(fresh),
            gear=model([0, 1, 2, 4, 5, 7, 8])(fresh),
            full=all_players(fresh),
            wrong=all_players(fresh[swap]),
            uniform=all_players(uniform),
        )
        if scope == "plain":
            np.testing.assert_allclose(results["side"], winners["fresh"], atol=1e-9)
        tests = (
            [("full", key) for key in results if key != "full"]
            + [(key, "direct") for key in ["side", "size", "team", "health", "gear"]]
            + [("direct", "original")]
        )
        compare(rows, meta, g, use, 16, scope, split, results, tests, ["winner"])

    evaluate("plain", state)
    evaluate("inventory", np.c_[state, stock])
    evaluate("exposed", np.c_[state, stock, exposure])
    print(split, "swappable kills", np.sum(target & use[u] & (count > 1)), flush=True)


if __name__ == "__main__":
    rows = []
    run(partial(experiment, cache={}, rows=rows, audit=[], extension=victim), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengevictim16_scores.csv", index=False, float_format="%.10f")

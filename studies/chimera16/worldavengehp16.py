"""Separate the exposed player's HP from team HP and cue type. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeexposure16 import OUT, compare, experiment, exposure, run


def health(rows, split, meta, g, use, mat, real, wrong, features, model, stock_only):
    swapped = real.copy()
    swapped[:, 0] = wrong[:, 0]
    cues = dict(optical=mat[:, 10], access=mat[:, 9], aim=mat[:, 7], damage=mat[:, 13:15].sum(1))
    np.testing.assert_allclose(cues["optical"], cues["aim"] * cues["access"], atol=1e-6)
    pairs = {}
    for key, cue in cues.items():
        x, r = [features(cue, inv)[:, [0, 1, 2, 3, 6]] for inv in (real, swapped)]
        np.testing.assert_array_equal(x[:, :4], r[:, :4])
        pairs[key] = (x, r)
    for name, keys in [
        ("seenHit", ["optical", "damage"]),
        ("lineHit", ["access", "damage"]),
        ("lineAim", ["access", "optical"]),
        ("combined", ["access", "optical", "damage"]),
    ]:
        pairs[name] = tuple(np.column_stack([pairs[key][i] for key in keys]) for i in [0, 1])
    for strength in [10, 30, 90]:
        scores = {"stock": stock_only}
        tests = []
        for name, (x, r) in pairs.items():
            trained = model(x, strength)
            team = x[:, np.arange(x.shape[1]) % 5 != 4]
            scores[name] = trained(x)
            scores[name + "Team"] = model(team, strength)(team)
            scores[name + "Swap"] = trained(r)
            scores[name + "Refit"] = model(r, strength)(r)
            tests.extend([(name, key) for key in ["stock", name + "Team", name + "Swap", name + "Refit"]])
        tests.extend([(name, "optical") for name in pairs if name != "optical"])
        compare(rows, meta, g, use, 16, f"hp{strength}", split, scores, tests, ["winner"])
    print(split, "HP controls", flush=True)


if __name__ == "__main__":
    rows = []
    run(partial(experiment, cache={}, rows=rows, audit=[], extension=partial(exposure, extension=health)), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengehp16_scores.csv", index=False, float_format="%.10f")

"""Equal-penalty contact summaries and live reassignment tests. Development only."""

import numpy as np
from gapfresh16 import rotate
from worldpooltrade16 import main as run


def ablate(models, aggregate, desc, health, row, p, q, after, hp):
    n = len(after)
    peer = rotate(after)
    index = np.full((n, 10, 10), -1)
    index[row, p, q] = np.arange(len(row))
    shooter = index[row, peer[row, p], q]
    target = index[row, p, peer[row, q]]
    for idx in (shooter, target):
        np.testing.assert_array_equal(np.sort(idx), np.arange(len(row)))
        np.testing.assert_allclose(aggregate("uniform", desc[idx]), aggregate("uniform"), atol=1e-8)
    full = models["weak"][0]
    fields = {
        "contact": full,
        "base": models["base"][0],
        "health": health,
        "best": models["best"][0],
        "uniform": models["uniform"][0],
        "noHealth": full[:, 3:],
        "noAim": np.delete(full, [3, 4], axis=1),
        "noDamage": np.delete(full, 5, axis=1),
        "noFire": np.delete(full, 6, axis=1),
        "noMotion": full[:, :7],
        "noKiller": np.delete(full, [1, 2], axis=1),
        "noHPdiff": full[:, 1:],
        "aim": full[:, :5],
        "motion": np.c_[health, full[:, 7:]],
        "damageFire": np.c_[health, full[:, 5:7]],
    }
    # Hold the weighting of every directed pair fixed. Swap the associated
    # evidence while preserving each side's unweighted feature distribution.
    for name, idx in [("shooter", shooter), ("target", target)]:
        for tag, cols in [("All", slice(None)), ("Action", slice(2, None)), ("Motion", slice(4, None))]:
            shifted = desc.copy()
            shifted[:, cols] = desc[idx, cols]
            fields[name + tag] = np.c_[health, aggregate("contact", shifted)]
    return {k: (x, 30) for k, x in fields.items()}


if __name__ == "__main__":
    run(ablate, "worldpoolablate16")

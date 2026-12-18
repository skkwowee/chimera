"""Adjust conditional first-loss pairs using smoke age and recent blast geometry."""

import numpy as np
from firstrike16 import I, J
from history16 import OUT
from perception16 import channels
from switchpair16 import evaluate


def geometry(h):
    info = channels(h, True)
    with np.load(OUT / "blastgeom-local.npz") as g:
        count = g["count"][:, I, J]
        age = g["age"][:, I, J] / 64
        gap = g["recent_gap"][:, I, J]
    np.testing.assert_array_equal(count > 0, info["smoke"][:, -1, I, J])
    visible = info["available"][:, -1, I, J] & (info["flash"][:, -1, I] <= 0)
    single = count == 1
    blast = single & np.isfinite(gap)
    near = blast & (gap <= 100)
    assert (blast & ~near & visible).any() and (near & visible).any()

    def stack(*cols):
        return np.dstack([*cols, *[v & visible for v in cols]]).astype("f")

    age_features = stack(single & (age < 1), single & (age >= 18), single & (age >= 20), count > 1)
    return age_features, dict(center=stack(blast), ray=stack(blast, near), near_only=stack(near))


if __name__ == "__main__":
    evaluate(geometry, "blastpair.csv", "age")

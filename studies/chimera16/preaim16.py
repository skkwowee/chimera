"""Ablate past shooting and precision, then compare pre-aim across sight openings."""

import numpy as np
from competition16 import degrees
from firehit16 import builder
from firstrike16 import I, J, main
from gunrace16 import features
from history16 import DEST, OUT


def recipes(h):
    valid, models = builder(h, True)
    base = models["joint"]
    del models
    hidden, _ = features(h)
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, :, I, J]
    opening = seen[:, -1] & ~seen[:, -2]
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -2, I, 2] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:, -1, I] > 0

    def precision(t):
        return np.exp(-degrees(h[:, t])[:, I, J] / 5)

    now = precision(-1)
    prior = precision(-2)
    # Rotate only historical alignment among other targets with the same current opening status.
    shift = np.broadcast_to(np.arange(50), valid.shape).copy()
    for s in (4, 3, 2, 1):
        candidate = I * 5 + (J + s) % 5
        shifted = valid[:, candidate] & (opening == opening[:, candidate])
        shift = np.where(valid & shifted, candidate, shift)
    np.testing.assert_array_equal(np.sort(shift, axis=1), np.broadcast_to(np.arange(50), valid.shape))
    alt = np.take_along_axis(prior, shift, 1)
    print("opening", opening.sum(), "changed", ((prior != alt) & opening).sum(), flush=True)
    current = np.dstack([opening, now, now * opening, opening * scope, opening * shots])

    def past(z):
        return np.dstack([z, z * opening, z * opening * now, z * opening * scope, z * opening * shots]).astype("f")

    return valid, dict(
        precision=np.dstack([base, hidden[:, :, :3]]),
        history=np.dstack([base, hidden[:, :, 9:]]),
        current=np.dstack([base, hidden, current]),
        prior=np.dstack([base, hidden, current, past(prior)]),
        lag=np.dstack([base, hidden, current, past(precision(-4))]),
        swap=np.dstack([base, hidden, current, past(alt)]),
    )


if __name__ == "__main__":
    main(recipes, "preaim", 320)

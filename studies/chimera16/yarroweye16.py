"""Yarrow. Training labels for the next visual opening.

Look another half second after the decision. Use static walls,
smokes, flash, scoped FOV and both live endpoints. Resolve several
opponents by best estimated visible aim, tie by slot. The label is
the closest-to-crosshair visible opponent, otherwise the opponent
most closely aiming at us with a possible screen, otherwise none.
Deaths, missing poses and round endings have no opening. Future
sample is used only as training supervision and retrospective score.
"""

import numpy as np
from dahliagrid16 import grid
from salalbank16 import geometry
from xenotimenet16 import REV, K, V
from yarrowbank16 import OUT, load

WINDOW = OUT / "yarroweye-local.npz"


def eye(g):
    possible = g[:, V, K, 3] > 0
    quality = g[:, V, K, 6]
    score = np.where(possible, quality, -1)
    outgoing = score.reshape(-1, 10, 5)
    incoming = score[:, REV].reshape(-1, 10, 5)
    return np.where(
        outgoing.max(2) >= 0, outgoing.argmax(2), np.where(incoming.max(2) >= 0, 5 + incoming.argmax(2), 10)
    )


def main():
    z, _ = load()
    from yarrowbank16 import source

    origin, _ = source()
    x = grid(origin)[:, 11:12]
    i = np.flatnonzero(z["active"])
    g = geometry(z["frame"], x[i], i, z["seconds"][i, None] + 0.5)[:, 0]
    target = np.full(z["live"].shape, 10)
    target[i] = eye(g)
    valid = (x[:, 0, :, 5] > 0) & (z["remaining"][:, None] >= 32)
    assert (target[~valid] == 10).all()
    assert (target[~z["live"]] == 10).all()
    print("visual", np.bincount(target[i][z["live"][i]]), flush=True)
    if WINDOW.exists():
        with np.load(WINDOW) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            np.testing.assert_array_equal(f["target"], target)
    else:
        np.savez(WINDOW, kills=z["kills"], target=target)


if __name__ == "__main__":
    main()

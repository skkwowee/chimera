"""Forecast damage from turns toward recently active opponents. No recorded audio."""

import numpy as np
from firehit16 import builder
from firstrike16 import I, J, angles, main
from history16 import OUT
from perception16 import channels, peer_index


def recipes(h):
    valid, models = builder(h, True)
    base = models["joint"]
    del models
    hist = np.load(OUT / "fireclock-local.npz")["counts"]
    source = hist[:, 2] > 0
    perm = peer_index(h[:, -1, :, 5] > 0)
    other = np.take_along_axis(source, perm, 1)
    prior = h[:, -2].copy()
    dist, before = angles(prior)
    prior[..., 3:5] = h[:, -1, :, 3:5]
    gain = angles(prior)[1] - before
    seen = channels(h, True)["unimpaired"]

    def add(shots):
        cols = []
        for i, j in ((I, J), (J, I)):
            nearby = np.exp(-dist[:, i, j] / 1000) * shots[:, j]
            hidden = nearby * ~seen[:, 0, i, j]
            change = gain[:, i, j]
            cols.extend([nearby, hidden, hidden * change, hidden * seen[:, 1, i, j], nearby * change])
        return np.dstack([base, *cols])

    return valid, dict(prior=add(source), peer=add(other), concurrent=add(hist[:, 3] > 0))


if __name__ == "__main__":
    main(recipes, "soundturn", horizon=320)

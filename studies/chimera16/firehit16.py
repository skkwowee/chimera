"""Add time since historical shooting to readiness and visibility."""

import sys

import numpy as np
from firstrike16 import I, J, main
from history16 import OUT
from readyhit16 import peer_index, recipes


def builder(h, pooled=False):
    valid, models = recipes(h)
    base = models["ready"]
    del models
    hist = np.load(OUT / "fireclock-local.npz")
    age = hist["age"]
    count = hist["counts"]
    z = np.stack(
        [age >= 0, np.where(age >= 0, np.exp(-age / 16), 0), count[:, -1] / 8, count[:, :-1].sum(1) / 24], -1
    ).astype("f")
    live = h[:, -1, :, 5] > 0
    if pooled:
        active = z * live[..., None]
        total = active.reshape(len(h), 2, 5, 4).sum(2)[:, np.arange(10) // 5]
        other = total - active
        team = np.dstack([base, total[:, I], total[:, J]])
        return valid, dict(
            team=team, other=np.dstack([base, other[:, I], other[:, J]]), joint=np.dstack([team, z[:, I], z[:, J]])
        )
    alt = np.take_along_axis(z, peer_index(live)[..., None], axis=1)
    return valid, dict(actual=np.dstack([base, z[:, I], z[:, J]]), peer=np.dstack([base, alt[:, I], alt[:, J]]))


if __name__ == "__main__":
    if "--pooled" in sys.argv:
        main(lambda h: builder(h, True), "firepool", horizon=320)
    else:
        main(builder, "firehit", horizon=320)

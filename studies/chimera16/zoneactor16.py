"""Train ten-player winner adapters with historical plant landmarks and sight cues."""

import sys

import numpy as np
from adapter16 import run
from history16 import OUT
from social16 import peer_index


def build(h):
    data = np.load(OUT / "priorzone-local.npz")
    active = data["source"] > 0
    # All distances use the same landmark chosen at the forecast cutoff.
    # Interpolate the two intervening half seconds, never beyond the cutoff.
    raw = data["dist"]
    d = np.stack([raw[:, 0], raw[:, :2].mean(1), raw[:, 1], raw[:, 1:].mean(1), raw[:, 2]], 1)
    live = h[:, -5:, :, 5] > 0
    route = d[..., 0]
    near = np.exp(-route / 700)
    advance = ((route[:, :1] - route) / 500).clip(-1, 1)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :, 0]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -5:]
    side = np.arange(10) // 5
    seen = seen & (side[:, None] != side)
    signal = seen.any(3)
    others = signal.reshape(len(h), 5, 2, 5).sum(3)[:, :, side] - signal.astype(int)
    exposed = seen.any(2)
    carrying = (seen * inv[:, :, None]).any(3)
    fixed = np.stack([live, inv, signal, others / 4, exposed, carrying], -1).astype("f")
    spatial = np.stack(
        [
            near,
            np.exp(-d[..., 1] / 700),
            advance,
            near * advance,
            route < 650,
            route < 1200,
            near * signal,
            advance * (others > 0),
        ],
        -1,
    ).astype("f")
    mask = active[:, None, None, None] & live[..., None]
    fixed *= mask
    spatial *= mask
    peer = peer_index(live.reshape(-1, 10)).reshape(live.shape)
    moved = np.take_along_axis(spatial, peer[..., None], axis=2)
    np.testing.assert_allclose(moved.reshape(-1, 5, 8).sum(1), spatial.reshape(-1, 5, 8).sum(1), atol=1e-6)

    def pack(x):
        return np.concatenate([fixed, x], -1)

    person = pack(spatial)
    return dict(person=person, peer=pack(moved), event=pack(spatial * 0), empty=person * 0)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, build, "zoneactor")

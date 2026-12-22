"""Brookite. Future sightlines as labels, never as input.

Match Anatase's 14,865 development pairs. Rebuild the estimated
screens every eighth of a second after the pause, including checking
the zero screen at the pause. Respect round end, death, scope,
flash reports, current smoke volumes at each sample, world rays to
head and torso. Keep both directions and other teammates' coverage.
No assertion about what a player perceived or about unseen moments
between samples. Evaluate the earliest sampled opposing appearance
to either candidate. Split exact ties equally across directed edges.
"""

import numpy as np
from anatasebank16 import BANK, OUT, load, tracks
from history16 import development
from perception16 import frame
from recoverfield16 import rays

FUTURE = OUT / "brookitebank-labels-local.npz"
BINS = np.array([24, 56, 96])


def exposure(z):
    e, _ = load()
    x = tracks(e)
    keys = {(r, t): h for h, (r, t) in enumerate(zip(e["r"], e["tick"], strict=True))}
    ix = np.array([keys[k] for k in zip(z["r"], z["tick"] - 32, strict=True)])
    n = len(ix)
    row = np.arange(n)
    order = z["order"]
    pos = x[ix[:, None, None], np.arange(7, 20)[None, :, None], order[:, None, :]]
    np.testing.assert_array_equal(pos[:, 0], z["pos"][:, 2])
    slots = z["i"] % 5
    valid = (pos[..., 5] > 0).any(2)
    a, h = np.nonzero(valid)
    observed = pos[a, h]
    d = development()[0].iloc[z["r"][a]].reset_index(drop=True)
    time = z["time"][a] + h / 8
    wall, smoke = rays(d, observed, time)
    view = np.zeros((n, 13, 10, 10), bool)
    for start in range(0, len(a), 8000):
        t = slice(start, start + 8000)
        f = observed[t]
        visible = frame(f, f[..., 10] > 0)[1]
        view[a[t], h[t]] = visible & wall[t] & ~smoke[t] & (f[:, :, 14, None] <= 0)

    def directed(m):
        return m[row[:, None], :, slots, 5:].transpose(0, 1, 3, 2)

    own = directed(view)
    rival = directed(view.swapaxes(2, 3))
    assert not own[..., 0].any()
    support = view[:, :, :5, 5:].sum(2)[:, None].transpose(0, 1, 3, 2) > own
    assert own.shape == rival.shape == support.shape == (n, 2, 5, 13)
    return dict(screen=own, threat=rival, cover=support)


def labels(screen):
    hit = screen[..., 1:]
    at = np.where(hit.any(-1), (hit.argmax(-1) + 1) * 8, 999)
    lag = at.min((1, 2))
    first = (at == lag[:, None, None]) & (at <= 96)
    weight = first / first.sum((1, 2), keepdims=True).clip(1)
    group = np.searchsorted(BINS, lag)
    y = weight[..., None] * (group[:, None, None, None] == np.arange(3))
    assert np.allclose(y.sum((1, 2, 3)), lag <= 96)
    return lag, y.astype("f")


def main():
    with np.load(BANK) as f:
        z = dict(f)
    data = exposure(z)
    lag, y = labels(data["screen"])
    print("first screen", y.sum((0, 1, 2)), (lag == 999).sum(), flush=True)
    print("opposing at pause", data["threat"][..., 0].any((1, 2)).sum(), flush=True)
    print("hit overlaps", ((y.sum(3) > 0) & (z["weights"] > 0)).sum(), flush=True)
    np.savez(FUTURE, r=z["r"], tick=z["tick"], **data)


if __name__ == "__main__":
    main()

"""Beryl. The first new estimated screen before a later exchange.

Label only. At +64 after a gun kill, consider opponents with neither
player estimated on the other's screen. Check four future poses at
8 Hz through +32 after decision. Start with the earliest new screen
in either direction. Prefer outgoing then best aim then lower slot
for simultaneous candidates. Incoming requires no selected outgoing.
All estimates use flash, scope, smoke and static cover. The clean
variant requires neither a discharge nor a gun injury exchange by
either marked player during the entire half-second. Filter candidates
before picking the first. Do not require either player to survive
beyond the observation. No new view is inferred at a missing pose.
"""

import numpy as np
from almandinebank16 import OUT, load, source
from almandinenet16 import K, V, targets
from dahliagrid16 import grid
from salalbank16 import geometry
from xenotimenet16 import REV

BANK = OUT / "berylopen-local.npz"


def labels(z, t, view, quality, period):
    n = len(z["r"])
    at = z["geom"][:, 1, V, K, 3].astype(bool)
    hidden = ~(at | at[:, REV])
    action = np.minimum(t["shots"], t["lag"])
    free = (action[:, V] > period) & (action[:, K] > period)
    use = hidden & free
    available = view & use[:, :, None]
    merit = np.where(available, quality, -1).reshape(n, 10, 5, 4)
    incoming = np.where(available[:, REV], quality[:, REV], -1).reshape(n, 10, 5, 4)
    m = np.concatenate([np.where(merit >= 0, 2 + merit, -1), incoming], axis=2)
    target = np.full((n, 10), 10)
    when = np.full((n, 10), 129)
    for j in range(4):
        ok = (m[:, :, :, j].max(2) >= 0) & (target == 10)
        target[ok] = m[:, :, :, j].argmax(2)[ok]
        when[ok] = (j + 1) * 8
    return target, when


def main():
    z, _ = load()
    orig, _ = source()
    t = targets(z)
    i = np.flatnonzero(z["active"])
    x = grid(orig)
    np.testing.assert_array_equal(x[i, 11], z["x"][i, 1])
    after = x[i, 12:16]
    offsets = np.arange(1, 5) * 8
    g = geometry(z["frame"], after, i, z["seconds"][i, None] + offsets / 64)
    view = np.zeros((len(x), 50, 4), bool)
    quality = np.zeros(view.shape, "f")
    view[i] = g[:, :, V, K, 3].transpose(0, 2, 1) > 0
    quality[i] = g[:, :, V, K, 6].transpose(0, 2, 1)
    valid = z["remaining"][:, None, None] >= offsets
    assert not (view & ~valid).any()
    info = dict(kills=z["kills"], view=view, quality=quality)
    for name, w in [("full", 0), ("clean", 32)]:
        y, k = labels(z, t, view, quality, w)
        info[name] = y
        info[name + "time"] = k
        hp = t["code"] < 140
        late = hp & (t["lag"] > 32)
        same = late & (t["code"] // 7 % 5 == y % 5) & (y != 10)
        print(name, np.bincount(y[i][z["live"][i]]), ((y != 10) & late).sum(), same.sum(), flush=True)
        assert not ((y != 10) & ~z["live"]).any()
    if BANK.exists():
        with np.load(BANK) as f:
            for name, val in info.items():
                np.testing.assert_array_equal(val, f[name])
    else:
        np.savez(BANK, **info)


if __name__ == "__main__":
    main()

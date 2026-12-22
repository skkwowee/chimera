"""Training and scoring targets to the first defuse and one second beyond.
Development only. Each event requires a subsequent attempt. When the
round ends without one, all five indicators are false. No generated
attribute is used as input. Alive at the start, fired beforehand,
took damage beforehand, fired in the first second from onset and died
during that second. Include players who died before the next press for
the two pre-attempt labels. Death and shooting after the press require
being alive on the press tick. A release does not end the window.
"""

import numpy as np
from fuseclock16 import rounds
from history16 import development
from kalmianet16 import OUT, cohort, data

BANK = OUT / "lavenderbank-local.npz"


def labels(z):
    with np.load(BANK) as a:
        for k in ("r", "tick", "who", "lag"):
            np.testing.assert_array_equal(z[k], a[k])
        return a["targets"]


def main():
    z = data()
    a = np.zeros_like(z["targets"])
    use = cohort(z) & (z["who"] < 10)
    for r, start, _bomb, x, e in rounds(development()[0]):
        ix = np.flatnonzero((z["r"] == r) & use)
        if not len(ix):
            continue
        for t in np.flatnonzero((x == 0).all((1, 2))):
            assert t > 0
            x[t] = x[t - 1]
        for j in ix:
            t = z["tick"][j] - start
            b = t + z["lag"][j]
            assert b > t and x[b, z["who"][j], 1]
            live = x[b, :, 0] > 0
            assert live[:5].any() == z["contested"][j]
            hp = x[t:b, :, 0]
            post = x[b : b + 65, :, 0]
            a[j, :, 0] = live
            a[j, :, 1] = e[t + 1 : b, :, 4].any(0)
            a[j, :, 2] = (hp < hp[0]).any(0)
            a[j, :, 3] = live & e[b : b + 64, :, 4].any(0)
            a[j, :, 4] = live & (post[-1] <= 0)
    a *= z["live"][..., None]
    np.testing.assert_array_equal(a[:, :5, 0].any(1), use & z["contested"])
    assert a[use, z["who"][use], 0].all()
    print(a.sum((0, 1)))
    np.savez(BANK, targets=a, **{k: z[k] for k in ("r", "tick", "who", "lag")})


if __name__ == "__main__":
    main()

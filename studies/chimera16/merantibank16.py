"""Meranti. Does a first loss turn into a lasting manpower deficit?

Iroko's development grid and event definitions. Score all pauses.
Labels only. A death on tick 64 is early. Balance means the same
number of players lost on each side since the pause with at least
one loss. Carry the counts through the five-second mark for rounds
that end earlier. The trade and survival window stays three seconds.
"""

import numpy as np
from cedarview16 import events
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK

FILE = OUT / "merantibank-local.npz"


def main():
    z = read()
    _, fall, _, _ = events(development()[0], z)
    with np.load(BANK) as f:
        r, g, clock, end, delay, live = (f[k] for k in ("r", "g", "clock", "end", "delay", "live"))
    np.testing.assert_array_equal(r, z["row"])
    np.testing.assert_array_equal(g, z["r"])
    np.testing.assert_array_equal(clock, z["tick"])
    dt = fall[g] - clock[:, None]
    lag = np.where((dt > 0) & (dt <= 320), dt, 999)
    dead = lag < 999
    assert not (dead & ~live).any()
    assert not (dead & (lag > z["remaining"][:, None])).any()
    first = lag.min(1)
    np.testing.assert_array_equal(np.where(first <= 192, first, 999), delay)
    assert np.array_equal(end == 0, first > 192)
    route = np.where(end == 0, 0, end + 6 * (first > 64))
    diff = dead[:, 5:].sum(1) - dead[:, :5].sum(1)
    net = np.where(first == 999, 0, 2 + np.sign(diff))
    path = net + 3 * ((first > 64) & (first < 999))
    np.savez(FILE, r=r, route=route, path=path, lag=lag, first=first, diff=diff)
    print(len(r), np.bincount(path), np.bincount(route))


if __name__ == "__main__":
    main()

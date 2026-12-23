"""Exact first-two gun death probabilities for piecewise link hazards.
Track the first victim and shooter only until a second death occurs."""

import numpy as np
from crocoiteeuclasekyaniteshot16 import FILE as REF
from crocoiteeuclasemicanet16 import FILE as NET
from crocoiteeuclasemicanet16 import OUT, SPLITS

FILE = OUT / "crocoiteeuclasemicatrade-local.npz"
MODES = ("zero", "shot", "one", "four")


def phi(x):
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)


def solve(rate):
    n = len(rate)
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    survival = np.ones((n, 1, 1))
    single = np.zeros((n, 10, 5))
    out = np.zeros((n, 4, 4))
    for h in range(4):
        v = rate[..., h].astype(float)
        incoming = v.sum(2)
        outgoing = v.reshape(n, 2, 5, 5).sum(2)[:, ::-1].reshape(n, 10)
        total = incoming.sum(1)[:, None, None]
        after = (total - (incoming + outgoing)[:, :, None]).clip(min=0)
        after[after < 1e-13] = 0
        kernel = np.exp(-np.minimum(total, after)) * phi(np.abs(total - after))
        pending = single * np.exp(-after) + survival * v * kernel
        reached = single + survival * v * phi(total) - pending
        assert reached.min() > -1e-10
        share = np.divide(reached.clip(min=0), after, out=np.zeros_like(reached), where=after > 0)
        trade = incoming[:, j] - v[:, j, i % 5]
        streak = outgoing[:, j] - v
        same = incoming.reshape(n, 2, 5).sum(2)[:, i // 5] - incoming[:, :, None]
        out[:, h] = np.stack([(share * x).sum((1, 2)) for x in (trade, streak, same, after)], 1)
        survival *= np.exp(-total)
        single = pending
    np.testing.assert_allclose(out[:, :, 3].sum(1) + single.sum((1, 2)) + survival[:, 0, 0], 1, atol=1e-10)
    assert out.min() > -1e-10
    return out.clip(min=0).cumsum(1)


def main():
    out = {}
    with np.load(NET) as a, np.load(REF) as c:
        for split in SPLITS:
            for mode in MODES:
                k = split + "_" + mode
                bank = c if k in c else a
                out[k] = solve(bank[k + "_rate"])
                np.testing.assert_allclose(out[k][:, -1, 3], bank[k][:, 33], atol=1e-9)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()

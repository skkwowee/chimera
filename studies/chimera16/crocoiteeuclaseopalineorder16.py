"""Piecewise exact first two deaths with separate return and streak rate adjustments."""

import numpy as np
from crocoiteeuclasemicatrade16 import phi, solve
from crocoiteeuclasenovadata16 import FILE as DATA
from crocoiteeuclaseopalinelaw16 import SPLITS, path, previous


def integrate(rate, initial=1, later=1, trade=1, streak=1):
    n = len(rate)
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    quiet = np.ones((n, 1, 1))
    one = np.zeros((n, 10, 5))
    mass = np.zeros((n, 2, 4))
    history = []
    for h in range(4):
        v = rate[..., h].astype(float)
        incoming = v.sum(2)
        outgoing = v.reshape(n, 2, 5, 5).sum(2)[:, ::-1].reshape(n, 10)
        total = incoming.sum(1)[:, None, None] * initial
        remaining = (incoming.sum(1)[:, None, None] - (incoming + outgoing)[:, :, None]).clip(0)
        back = (incoming[:, j] - v[:, j, i % 5]).clip(0)
        again = (outgoing[:, j] - v).clip(0)
        same = (incoming.reshape(n, 2, 5).sum(2)[:, i // 5] - incoming[:, :, None]).clip(0)
        other = (remaining - same - back).clip(0)
        parts = np.stack([back * trade, again * streak, other, (same - again).clip(0)], -1) * later
        after = parts.sum(3)
        after[after < 1e-13] = 0
        kernel = np.exp(-np.minimum(total, after)) * phi(abs(total - after))
        pending = one * np.exp(-after) + quiet * v * initial * kernel
        arrived = one + quiet * v * initial * phi(total) - pending
        assert arrived.min() > -1e-10
        factor = np.divide(arrived.clip(0), after, out=np.zeros_like(one), where=after > 0)
        mass += (parts * factor[..., None]).reshape(n, 2, 25, 4).sum(2)
        quiet *= np.exp(-total)
        one = pending
        item = np.c_[quiet[:, 0, 0], one.reshape(n, 2, 25).sum(2), mass.reshape(n, 8)]
        np.testing.assert_allclose(item.sum(1), 1, atol=1e-9)
        history.append(item)
    return np.stack(history, 1)


def main():
    with np.load(DATA) as f:
        v = f["full"]
        help0 = v[..., 1]
        wrong = f["wrong"][..., 1]
        now = f["now"][..., 1]
        fire = v[..., 6]
        step = v[..., 8]
        hit = v[..., 10]
        peer = f["peer"][..., 6]
        old = f["old"][..., 6]
    modes = dict(
        base={},
        up=dict(initial=1.1, later=1.1),
        first=dict(initial=1.1),
        later=dict(later=1.25),
        allfast=dict(later=1.5),
        back=dict(trade=1.5),
        twice=dict(trade=2),
        low=dict(trade=0.75),
        streak=dict(streak=1.5),
        both=dict(trade=1.5, streak=1.5),
        cover=dict(trade=1 + help0),
        wrong=dict(trade=1 + wrong),
        now=dict(trade=1 + now),
        fire=dict(trade=1 + fire),
        peer=dict(trade=1 + peer),
        old=dict(trade=1 + old),
        step=dict(trade=1 + step),
        hit=dict(trade=1 + hit),
    )
    out = {}
    with np.load(previous("base")) as f:
        for split in SPLITS:
            rate = f[split]
            for mode, kw in modes.items():
                law = integrate(rate, **kw)
                if mode in ("base", "up"):
                    ref = solve(rate * (1.1 if mode == "up" else 1))
                    mass = law[:, :, 3:].reshape(len(rate), 4, 2, 4).sum(2)
                    np.testing.assert_allclose(mass[:, :, :2], ref[:, :, :2], atol=1e-7)
                    np.testing.assert_allclose(mass.sum(2), ref[:, :, 3], atol=1e-7)
                out[split + "_" + mode] = law
            print(split)
    np.savez(path("order"), **out)


if __name__ == "__main__":
    main()

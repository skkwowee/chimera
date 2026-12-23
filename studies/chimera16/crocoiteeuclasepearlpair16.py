"""Recover the Opaline first victim and shooter joint with each next event."""

import numpy as np
from crocoiteeuclasemicatrade16 import phi
from crocoiteeuclaseopalinelaw16 import SPLITS
from crocoiteeuclaseopalinelaw16 import path as old
from crocoiteeuclasepearldata16 import load, path


def pairlaw(rate, trade=1.35):
    n = len(rate)
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    quiet = np.ones((n, 1, 1))
    one = np.zeros((n, 10, 5))
    mass = np.zeros((n, 10, 5, 4))
    lag = np.zeros_like(one)
    for h in range(4):
        v = rate[..., h].astype(float)
        incoming = v.sum(2)
        outgoing = v.reshape(n, 2, 5, 5).sum(2)[:, ::-1].reshape(n, 10)
        total = incoming.sum(1)[:, None, None]
        remaining = (total - (incoming + outgoing)[:, :, None]).clip(0)
        back = (incoming[:, j] - v[:, j, i % 5]).clip(0)
        again = (outgoing[:, j] - v).clip(0)
        same = (incoming.reshape(n, 2, 5).sum(2)[:, i // 5] - incoming[:, :, None]).clip(0)
        parts = np.stack([back * trade, again, (remaining - same - back).clip(0), (same - again).clip(0)], -1)
        after = parts.sum(3)
        after[after < 1e-13] = 0
        kernel = np.exp(-np.minimum(total, after)) * phi(abs(total - after))
        pending = one * np.exp(-after) + quiet * v * kernel
        arrived = one + quiet * v * phi(total) - pending
        factor = np.divide(arrived.clip(0), after, out=np.zeros_like(one), where=after > 0)
        mass += parts * factor[..., None]
        lag += (h + 0.5) * quiet * v * phi(total)
        quiet *= np.exp(-total)
        one = pending
    return np.concatenate([one[..., None], mass], -1), lag


def aggregate(a, law, quiet):
    q, i = a["q"], a["i"]
    out = np.zeros((len(quiet), 11))
    out[:, 0] = quiet
    for j in range(5):
        col = 1 + i // 5 if j == 0 else 2 + 4 * (i // 5) + j
        np.add.at(out, (q, col), law[:, j])
    return out


def main():
    b, _, _, _ = load()
    out = {}
    with np.load(path("data")) as a, np.load(old("gradient")) as g, np.load(old("hybrid")) as h:
        ix = a["q"], a["i"], a["k"]
        for split in SPLITS:
            law, lag = pairlaw(g[split].astype(float) * 1.025)
            ref = h[split + "_adjust_order"][:, -1]
            np.testing.assert_allclose(aggregate(a, law[ix], ref[:, 0]), ref, atol=1e-9)
            out[split] = law[ix]
            out[split + "_lag"] = lag[ix] / law[ix].sum(1).clip(1e-20)
            print(split)
    np.savez(path("pair"), **out)


if __name__ == "__main__":
    main()

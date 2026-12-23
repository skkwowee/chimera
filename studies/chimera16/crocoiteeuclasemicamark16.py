"""Exact first-two gun death probabilities for piecewise link hazards.
Track the first victim and shooter only until a second death occurs."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import DATA, OUT, SPLITS
from crocoiteeuclasemicanet16 import FILE as NET
from crocoiteeuclasemicatrade16 import FILE as REF

FILE = OUT / "crocoiteeuclasemicamark-local.npz"
MODES = ("plain", "soft", "double", "strong", "wrong", "global", "share", "late", "fast", "repeat")


def phi(x):
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)


def solve(rate, perm, mode):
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
        trade = incoming[:, j] - v[:, j, i % 5]
        streak = outgoing[:, j] - v
        same = incoming.reshape(n, 2, 5).sum(2)[:, i // 5] - incoming[:, :, None]
        boost = {"plain": 0.0, "soft": 0.5, "strong": 1.75, "late": float(h >= 2), "fast": float(h < 2)}.get(mode, 1.0)
        if mode == "wrong":
            donor = perm[:, j]
            after = after + boost * (
                incoming[np.arange(n)[:, None, None], donor] - v[np.arange(n)[:, None, None], donor, i % 5]
            )
            trade = trade * (1 + boost * (donor == j))
        elif mode == "global":
            for arr in [trade, streak, same, after]:
                arr *= 1.3
        elif mode == "repeat":
            after = after + streak
            same = same + streak
            streak = 2 * streak
        else:
            shift = after + boost * trade
            scale = after / shift.clip(min=1e-13) if mode == "share" else 1.0
            after = shift * scale
            trade = trade * (1 + boost) * scale
            same = same * scale
            streak = streak * scale
        kernel = np.exp(-np.minimum(total, after)) * phi(np.abs(total - after))
        pending = single * np.exp(-after) + survival * v * kernel
        reached = single + survival * v * phi(total) - pending
        assert reached.min() > -1e-10
        share = np.divide(reached.clip(min=0), after, out=np.zeros_like(reached), where=after > 0)
        out[:, h] = np.stack([(share * x).sum((1, 2)) for x in (trade, streak, same, after)], 1)
        survival *= np.exp(-total)
        single = pending
    np.testing.assert_allclose(out[:, :, 3].sum(1) + single.sum((1, 2)) + survival[:, 0, 0], 1, atol=1e-10)
    assert out.min() > -1e-10
    return out.clip(min=0).cumsum(1)


def main():
    out = {}
    with np.load(NET) as a, np.load(REF) as c, np.load(DATA) as b:
        perm = rotate(b["alive"])
        for split in SPLITS:
            v = a[split + "_one_rate"]
            for mode in MODES:
                x = solve(v, perm, mode)
                assert (x[:, :, 0] + x[:, :, 2] <= x[:, :, 3] + 1e-9).all()
                assert (x[:, :, 1] <= x[:, :, 2] + 1e-9).all()
                if mode == "plain":
                    np.testing.assert_allclose(x, c[split + "_one"], atol=1e-10)
                if mode == "share":
                    np.testing.assert_allclose(x[:, :, 3], c[split + "_one"][:, :, 3], atol=1e-10)
                out[split + "_" + mode] = x
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()

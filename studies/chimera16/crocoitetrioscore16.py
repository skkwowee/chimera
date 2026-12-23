"""Joint probability scores over all ordered trades plus a null event.
Use equal round weights and a returner rotation preserving each pair mass."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, development, g, sample, score, units
from crocoitetrioreply16 import EDGE, FILE, K, R


def lift(f, b, split, mode="full", start=None):
    pair = f[split + "_" + (mode if start is None else start)][:, :50]
    prob = np.zeros((*pair.shape, 4), "f")
    prob[b["r"], b["j"]] = b[split + "_" + mode]
    return pair[:, :, None] * prob


def rotate(live):
    valid = live[:, R]
    perm = np.broadcast_to(np.arange(4), valid.shape).copy()
    for j in (3, 2, 1):
        other = (np.arange(4) + j) % 4
        perm = np.where(valid & valid[:, :, other], other, perm)
    return perm


def metrics(p, truth, slot, trade):
    n = len(p)
    ix = np.arange(n)
    y = truth.clip(max=49)
    mass = p.sum((1, 2), dtype=float)
    assert (mass <= 1.00001).all()
    pair = p.sum(2)
    top = p.reshape(n, -1).argmax(1)
    joint = p[ix, y, slot.clip(max=3)]

    def log(v):
        return -np.log(v.astype(float).clip(1e-12, 1))

    ll = log(np.where(trade, joint, 1 - mass))
    binary = log(np.where(trade, mass, 1 - mass))
    brier = (p * p).sum((1, 2)) + (mass - trade) ** 2 + trade * (1 - 2 * joint)
    edge = pair[ix, y]
    cond = log(joint / edge.clip(1e-12))
    identity = log(joint / mass.clip(1e-12))
    np.testing.assert_allclose(ll[trade], (binary + identity)[trade], atol=1e-5)
    return np.c_[ll, binary, brier, (mass - trade) ** 2], np.c_[
        identity, cond, top != 4 * y + slot, pair.argmax(1) != truth, p[ix, y].argmax(1) != slot
    ]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(EDGE) as f, np.load(FILE) as b:
        s, h, pair, slot, trade, live = [f[k] for k in ("s", "h", "pair", "slot", "trade", "live")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        y = pair.clip(max=49)
        seen = z["view"][s, np.searchsorted(z["hs"], h), R[y, slot.clip(max=3)], K[y]]
        choice = live[:, R][np.arange(len(s)), y].sum(1) > 1
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32))
        actual = units(
            dict(r=ids), r, dict(trade=trade, choice=trade & choice, hidden=trade & ~seen, clear=trade & seen)
        )
        perms = rotate(live)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            full = lift(f, b, split)
            base, identity = {}, {}
            for name in ("full", "basic", "mute", "still", "rotate", "uniform", "alone", "edge", "reply"):
                if name == "alone" and split != "strict":
                    continue
                if name == "rotate":
                    p = np.take_along_axis(full, perms, axis=2)
                elif name == "uniform":
                    allowed = live[:, R]
                    p = full.sum(2, keepdims=True) * allowed / allowed.sum(2, keepdims=True).clip(1)
                elif name == "full":
                    p = full
                elif name == "edge":
                    p = lift(f, b, split, "full", "basic")
                elif name == "reply":
                    p = lift(f, b, split, "basic", "full")
                else:
                    p = lift(f, b, split, name, "full" if name == "alone" else None)
                if name in ("rotate", "uniform"):
                    np.testing.assert_allclose(p.sum(2), full.sum(2), atol=1e-6)
                base[name], identity[name] = metrics(p, pair, slot, trade)
            score(rows, d, plan, split, "joint", base, ["log", "binary", "brier", "trade"], "full")
            score(
                rows,
                d,
                actual,
                split,
                "who",
                identity,
                ["log", "return_log", "triple_error", "pair_error", "return_error"],
                "full",
            )
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetrioscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

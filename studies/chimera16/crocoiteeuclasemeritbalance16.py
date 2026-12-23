"""Match first casualty side with event count fixed and no new sequence support."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import SIDE
from crocoiteeuclaseknellscore16 import load, load_data, losses, score, truth, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, store

FIRST = np.array([0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1])
COUNT = np.eye(3)[[0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]]


def side(p):
    return (p @ FIRST) / p[:, 1:].sum(1).clip(1e-14)


def adjust(p, s):
    # Shared odds multiplier across the two nonzero event counts.
    total = p @ COUNT
    a = p @ (COUNT * FIRST[:, None])
    b = total - a
    want = s * total[:, 1:].sum(1)
    low = np.full(len(p), -24.0)
    high = -low
    for _ in range(42):
        mid = (low + high) / 2
        factor = np.exp(mid[:, None])
        now = (total * a * factor / (b + a * factor).clip(1e-30)).sum(1)
        low, high = np.where(now < want, mid, low), np.where(now < want, high, mid)
    q = p * np.exp(mid[:, None] * FIRST)
    q *= total[:, COUNT.argmax(1)] / ((q @ COUNT)[:, COUNT.argmax(1)]).clip(1e-30)
    np.testing.assert_allclose(q @ COUNT, total, atol=1e-9)
    assert not q[p == 0].any()
    return q


def main():
    b, z, d, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("factor")) as a, np.load(store("side")) as bank, np.load(knell("price")) as price:
        q = a["q"]
        keep = f["keep"][q]
        y = truth(f)[q]
        hit = y[:, 0] == 0
        g = units(dict(r=ids), r[q], dict(all=keep))
        given = units(dict(r=ids), r[q], dict(first=keep & hit))
        target = b["win"][q]
        for split in SPLITS:
            k = split + "_"
            base = a[k + "full_law"]
            joint = price[k + "joint"][q]
            vals = {}
            sides = {}
            direct = {}
            for name in ("stock", "range", "axis", "aim", "help", "wrong", "lag"):
                direct[name] = losses(target, bank[k + name + "_win"])
                for alpha in (0, 0.5, 1):
                    if not alpha and name != "stock":
                        continue
                    tag = "base" if not alpha else name + ("Half" if alpha == 0.5 else "")
                    p = (
                        base
                        if not alpha
                        else adjust(base, (1 - alpha) * side(base) + alpha * bank[k + name + "_first"])
                    )
                    pred = (p * joint).sum(1)
                    vals[tag] = np.c_[((p - y) ** 2).sum(1), ((p - y) @ SIDE) ** 2, losses(target, pred)]
                    sides[tag] = losses(y @ FIRST, side(p))
            for ref in ("base", "aimHalf"):
                score(rows, d, g, split, "path", vals, ["exchange", "net", "win", "log"], ref)
                score(rows, d, given, split, "first", sides, ["side", "log"], ref)
            score(rows, d, g, split, "direct", direct, ["win", "log"], "stock")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritbalance.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

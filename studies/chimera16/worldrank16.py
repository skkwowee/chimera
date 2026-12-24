"""Which surviving teammate gets the trade? Conditional ranking, development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldbroad16 import OUT, compare, core, panel


def main():
    d, meta, r, g, u, s, v, rev, keep, nine, simple, x, back, _, _, label, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    live = t["x"][:, -1, :, 5] > 0
    candidate = live & (np.arange(10) // 5 != opener[:, None] // 5)
    eligible = keep & (candidate.sum(1) > 1)
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    trade = np.zeros((n, 10), bool)
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][h]
        ok = (dt > 0) & (dt <= 128) & (kind == 1) & (a >= 0) & (b == opener[h]) & (gun == 1) & (a // 5 != b // 5)
        trade[h, a[ok]] = True
    assert not (trade & ~candidate).any()
    assert trade.sum(1).max() == 1
    attack = v == opener[u]
    first = np.bincount(u, attack & label[:, 0], minlength=n) > 0
    assert not (first & ~trade.any(1)).any()

    def matrix(score):
        z = np.zeros_like(trade, dtype=float)
        z[u[attack], s[attack]] = score[attack]
        return z

    # Fordrole static indices after dropping flags 4 and 5.
    dist = matrix(simple[:, 6])
    aim = matrix(simple[:, 14] + simple[:, 15])
    sight = matrix(simple[:, 21] + simple[:, 22])

    def line(path):
        return matrix(path[:, -3] + path[:, -1])

    projected = line(x)
    peer = rotate(live)
    scores = dict(
        near=dist,
        aim=aim,
        visible=sight + 0.01 * dist,
        forward=projected + 0.01 * dist,
        back=line(back) + 0.01 * dist,
        wrong=projected[ix[:, None], peer] + 0.01 * dist,
    )

    def loss(score):
        best = (np.where(candidate, score, -np.inf).max(1, keepdims=True) == score) & candidate
        return 1 - (best * trade).sum(1, keepdims=True) / best.sum(1, keepdims=True).clip(min=1)

    err = {name: loss(val) for name, val in scores.items()}
    rows = []
    for name, pick in [("all", keep), ("outside_nine", ~nine), ("first", first), ("intervening_or_tie", ~first)]:
        mask = eligible & trade.any(1) & pick
        print(name, mask.sum(), {k: round((1 - vv[mask]).sum(), 2) for k, vv in err.items()})
        compare(
            rows,
            meta,
            g,
            mask,
            128,
            name,
            "descriptive",
            err,
            [("forward", j) for j in scores if j != "forward"] + [("aim", "near")],
            ["rank_error"],
        )
    pd.DataFrame(rows).to_csv(OUT / "worldrank16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

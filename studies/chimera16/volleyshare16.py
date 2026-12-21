"""Allocate the team kill difference Brier gain over the pooled softmax.

Average the marginal loss reduction over each order of replacing
three parts. A missing conditional split defaults to the other model's
distribution. These are forecast accounting terms, not causal effects.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development
from volleygrid16 import read
from volleyjoint16 import NET, encode


def parts(p, other):
    one = p[:, 1:3].sum(1)
    two = p[:, 3:].sum(1)

    def ratio(a, b, alt):
        return np.divide(a, b, out=alt.copy(), where=b > 0)

    left = ratio(p[:, 1], one, other[:, 1] / other[:, 1:3].sum(1).clip(min=1e-20))

    def sides(q):
        return np.c_[q[:, 4] + q[:, 6], q[:, 3] + q[:, 5]]

    both = ratio(sides(p), two[:, None], sides(other) / other[:, 3:].sum(1)[:, None].clip(min=1e-20))
    return np.c_[one, two], left, both


def main():
    d = development()[0]
    t = read()
    y = encode(t)[0] @ NET
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        with (
            np.load(OUT / f"volleydirect-{split}-local.npz") as f,
            np.load(OUT / f"volleyjoint-{split}-local.npz") as g,
        ):
            r = f["r"]
            np.testing.assert_array_equal(r, g["r"])
            a, b = f["direct"], g["full"]
        loc = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][loc], r)
        x, z = parts(a, b), parts(b, a)

        def loss(mask, x=x, z=z, loc=loc):
            mass, side, both = [z[j] if j in mask else x[j] for j in range(3)]
            one, two = mass.T
            left, right = (both * two[:, None]).T
            pred = np.c_[left, one * (1 - side), 1 - one - left - right, one * side, right]
            return ((pred - y[loc]) ** 2).sum(1)

        delta = np.zeros((len(r), 3))
        for order in permutations(range(3)):
            for j, k in enumerate(order):
                delta[:, k] += (loss(order[:j]) - loss(order[: j + 1])) / 6
        np.testing.assert_allclose(delta.sum(1), ((a @ NET - y[loc]) ** 2 - (b @ NET - y[loc]) ** 2).sum(1), atol=2e-6)
        w = np.ones(len(r)) / len(r)
        for k, name in enumerate(["count", "one_side", "two_balance"]):
            rows.append(
                dict(split=split, part=name, n=len(r), gain=w @ delta[:, k], **compare(d.iloc[r], delta[:, k], w))
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleyshare.csv", index=False)
    print(df[["split", "part", "gain", "event_low", "event_high"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

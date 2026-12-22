"""Braunite. Score the integrated first casualty and follow-up model.

Primary is strict five-second subset summed Brier against the existing
Deep model (same matchup features, 696 updates, three seeds and folds).
Auxiliary shares the first-victim target, without using it to constrain
the loss set. Random models a random member of each observed set.
First-victim ties share credit. The uniform baseline chooses a victim
uniformly within each nonempty predicted set. Development.
"""

import numpy as np
import pandas as pd
from braunitebridge16 import reserves
from braunitestage16 import CACHE, FILE, OUT, development, gather, labels
from columbitebranch16 import BITS, DIFF, GAIN, IDS
from columbitecompare16 import FILE as DEEP
from columbitescore16 import loss
from smithsonitescore16 import assess, sample, screen


def targets(lag):
    no = lag.min(1) > 320
    first = (lag == lag.min(1, keepdims=True)) & ~no[:, None]
    return np.c_[first / first.sum(1, keepdims=True).clip(1), no]


def law(z, s):
    with np.load(CACHE / f"braunitestage-{s}-local.npz") as h:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], h[k])
        q = h["q"]
    np.testing.assert_allclose(q.sum(1), 1, atol=2.0e-6)
    return q


def main():
    z = sample()
    idx, lag = labels(z)
    frame = development()[0].iloc[z["r"]]
    quiet = reserves(z)[1]
    first = targets(lag)
    masks = dict(
        all=np.ones(len(idx), bool),
        hidden=screen(z),
        even=np.diff(z["live"].reshape(-1, 2, 5).sum(2), axis=1)[:, 0] == 0,
    )
    rows = []
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        q = law(z, s)
        a = gather(DEEP, z, s)["deep"]
        hazard = {k: v[:, 50:] for k, v in p.items() if k != "random"}
        uniform = q @ (BITS / BITS.sum(1, keepdims=True).clip(1))
        hazard["uniform"] = np.c_[uniform, q[:, 0]]
        np.testing.assert_allclose(q @ BITS, p["first"][:, 36:46], atol=3e-6)
        p["deep"] = np.c_[a[:, :46], a[:, 71:75]]
        for tag, m in masks.items():
            if s != "strict" and tag != "all":
                continue

            def score(k, y, v, m=m, s=s, tag=tag):
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    tag + "_" + k,
                    y[m],
                    {k: a[m] for k, a in v.items()},
                    ["first"],
                )

            def losses(k, v, s=s, m=m, tag=tag):
                loss(rows, dict(r=z["r"][m]), frame.iloc[m], s, tag + "_" + k, {k: b[m] for k, b in v.items()}, "first")

            losses("set", {k: a[:, 48] for k, a in p.items()})
            losses("log", {k: a[:, 49] for k, a in p.items()})
            score("initial", first, hazard)
            score(
                "initial_quiet",
                (first[:, :10] * quiet).sum(1),
                {k: (a[:, :10] * quiet).sum(1) for k, a in hazard.items()},
            )
            score("win", z["win"], {k: a[:, 46] for k, a in p.items()})
            score("count", np.eye(36)[IDS[idx]], {k: a[:, :36] for k, a in p.items()})
            score("gain", GAIN[idx], {k: a[:, :36] @ np.eye(3)[np.sign(DIFF) + 1] for k, a in p.items()})
            score("person", BITS[idx], {k: a[:, 36:46] for k, a in p.items()})
            losses(
                "quiet",
                {k: (((a[:, 36:46] - BITS[idx]) ** 2) * quiet).sum(1) / quiet.sum(1).clip(1) for k, a in p.items()},
            )
    pd.DataFrame(rows).to_csv(OUT / "braunitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

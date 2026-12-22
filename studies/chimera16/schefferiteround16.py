"""Schefferite. Does the blend gain depend on long firing sequences?

Within each round take the mean of squared errors, not the loss of
a mean probability. Compare equal rounds, equal players within each
round, and first reading per active player. Round identifiers point
to one development row per round. The two-seed tactical price and
two-seed direct win blend is compared with four direct seeds. Price
omits the victim's gear. Series intervals keep forecasts fixed.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import development, g, m
from johannsenitescore16 import price
from schefferitelayer16 import FILE as LAYER
from schefferitenet16 import FILE
from schefferitescore16 import link


def mean(x, idx):
    return np.bincount(idx, x) / np.bincount(idx)


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(LAYER) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    d = development()[0]
    r = z["r"]
    rounds, group = np.unique(r, return_inverse=True)
    codes, idx = np.unique(group * 10 + z["u"], return_inverse=True)
    order = np.argsort(z["t"], kind="stable")
    first = order[np.unique(idx[order], return_index=True)[1]]
    assert np.array_equal(idx[first], np.arange(len(codes)))
    frame = d.iloc[rounds].reset_index(drop=True)
    assert not frame.duplicated(["series", "demo", "round"]).any()
    rich = dict(z, core=np.c_[z["core"], z["margin"]])
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        linear, law = price(rich, cv)
        direct = z[split + "_real"].astype(float)
        ensemble = (direct + z[split + "_replicate"]) / 2
        arms = dict(direct=ensemble, linear=linear)
        for tag in ("base", "layer"):
            v = link(z[split + "_" + tag], law)
            arms[tag] = (direct + v) / 2
        errors = {}
        for key, v in arms.items():
            x = (v - z["win"]) ** 2
            errors[key] = np.c_[mean(x, group), mean(mean(x, idx), codes // 10), mean(x[first], codes // 10)]
        for a, b in (("linear", "direct"), ("direct", "base"), ("direct", "layer"), ("base", "layer")):
            g.summarize(
                rows,
                frame,
                "round",
                split,
                "balanced",
                a + "_vs_" + b,
                ["per_round", "per_player", "first_player"],
                errors[a],
                errors[b],
            )
        print(split, len(rounds), len(codes), flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "schefferiteround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Keep the two-second death mass fixed. Compare earlier joint timing, pair and return forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import baseline, next_death
from crocoiteeuclasexylembranch16 import MODES, V
from crocoiteeuclasexylemscore16 import OUT, SPLITS, anchor, load, marginal, old, path, score, store, units, wake


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"]
        row, col = np.where(f["mask"])
    keep = a["32_valid"] & a["ok"]
    groups = units(dict(r=ids), r, dict(all=keep))
    with (
        np.load(store("branch")) as branch,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
    ):
        for split in SPLITS:
            rate = g[split] * 1.025
            _, prior = baseline(rate, 32)
            rate[..., 0] = 0
            p, _ = anchor(prior, duel, split)
            first = pair[split + "_32_help"] * p.sum(1, keepdims=True)
            for j, h in enumerate((64, 96)):
                past = next_death(rate, np.full(len(r), h))
                proportion = past.sum(1, keepdims=True) / prior.sum(1, keepdims=True).clip(1e-15)
                preds = dict(original=first * proportion, flat=first * ((j + 1) / 3))
                for tag in MODES:
                    prob = branch[split + "_" + tag + "_time"][:, : j + 1].sum(1)
                    m = np.zeros_like(first)
                    m[row, col] = first[row, col] * prob
                    preds[tag] = m
                truth = y & (a["lag"] <= h)[:, None]
                victim, _ = marginal(truth)
                back = a["killer"][:, None] == V
                vals = {}
                for name, m in preds.items():
                    v, _ = marginal(m)
                    mass = (m.sum(1) - truth.sum(1)) ** 2
                    vals[name] = np.c_[
                        mass,
                        mass + ((m - truth) ** 2).sum(1),
                        mass + ((v - victim) ** 2).sum(1),
                        (((m - truth) * back).sum(1)) ** 2,
                    ]
                score(rows, d, groups, split, "tick" + str(h), vals, ["event", "pair", "victim", "return"], "help")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

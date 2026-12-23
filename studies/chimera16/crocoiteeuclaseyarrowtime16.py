"""Test short-horizon forecasts against direct event and pair-conditional time models."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import baseline, next_death
from crocoiteeuclasexylemscore16 import OUT, SPLITS, anchor, load, marginal, old, path, score, unit, units, wake
from crocoiteeuclaseyarrownet16 import prev, store


def estimates(split, p, pair, race, net):
    cue = race[split + "_32_cue"]
    prob = 0.3 * p.sum(1, keepdims=True) + 0.7 * cue.sum(1, keepdims=True)
    clean = pair[split + "_32_help"]
    return prob, (clean + unit(cue)) / 2, (clean + unit(net[split + "_nostep"])) / 2


def bins(first, row, col, branch, split, h, tag):
    v = np.zeros_like(first)
    v[row, col] = first[row, col] * branch[split + "_" + tag + "_time"][:, :h].sum(1)
    return v


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prev("data")) as f:
        row, col = np.where(f["mask"])
        y = f["y"]
    groups = units(dict(r=ids), r, dict(all=a["32_valid"] & a["ok"]))
    with (
        np.load(store("net")) as net,
        np.load(store("hazard")) as hazard,
        np.load(prev("race")) as race,
        np.load(prev("pair")) as pair,
        np.load(prev("branch")) as branch,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
    ):
        for split in SPLITS:
            rate = g[split] * 1.025
            _, prior = baseline(rate, 32)
            rate[..., 0] = 0
            p, _ = anchor(prior, duel, split)
            prob, base, first = estimates(split, p, pair, race, net)
            for h, tick in enumerate((64, 96, 128), 1):
                target = y & (a["lag"] <= tick)[:, None]
                victim, _ = marginal(target)
                previous = pair[split + "_32_help"] * p.sum(1, keepdims=True)
                past = next_death(rate, np.full(len(r), tick))
                frac = past.sum(1, keepdims=True) / prior.sum(1, keepdims=True).clip(1e-15)
                pred = {
                    name: bins(first * prob, row, col, branch, split, h, name)
                    for name in ("help", "wrong", "duel", "sound")
                }
                pred["previous"] = bins(previous, row, col, branch, split, h, "help")
                pred["cue"] = bins(base * prob, row, col, branch, split, h, "help")
                pred["survival"] = first * prob * frac
                direct = hazard[f"{split}_cue{tick}"][:, None]
                pred["direct"] = unit(pred["help"]) * direct
                pred["blend"] = 0.5 * (pred["help"] + pred["direct"])
                vals = {}
                for name, m in pred.items():
                    v, _ = marginal(m)
                    event = (m.sum(1) - target.sum(1)) ** 2
                    ret = v[np.arange(len(r)), a["killer"]] - victim[np.arange(len(r)), a["killer"]]
                    vals[name] = np.c_[
                        event, event + ((v - victim) ** 2).sum(1), event + ((m - target) ** 2).sum(1), ret**2
                    ]
                score(rows, d, groups, split, "tick" + str(tick), vals, ["event", "joint", "pair", "return"], "help")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowtime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Given an opening, separate order, identity and return fire."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurdata16 import OUT
from crocoiteeuclasespurfield16 import G, relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)

    r = n["r"]
    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")

    event = a["kill"] > 0
    trade = a["trade"] > 0

    with np.load(store("field")) as field:
        i, j = field["i"], field["j"]
    g = G[j]
    reply = read("reply")
    net = read("choice")
    obs = reply["true"]

    def total(p):
        return np.bincount(i, weights=p)

    rows = []
    for split in SPLITS:
        k = split + "_"
        losses = {}
        for name in ["base", "range", "motion", "view", "lag", "swap", "support", "action", "wrong"]:
            p = net[k + name]
            peak = np.zeros(len(r))
            np.maximum.at(peak, i, p)
            top = p == peak[i]
            miss = 1 - total(top & obs) / total(top)
            side = total(p * (g >= 5))
            losses[name] = np.c_[miss, total((p - obs) ** 2), (side - (a["g"] >= 5)) ** 2]
        turns = {}
        for name in ["team", "motion", "pair", "range", "sight", "support", "wrong", "stale", "both", "action"]:
            t = reply[k + name]
            turns[name] = np.c_[(total(obs * t) - trade) ** 2, (total(net[k + "view"] * t) - trade) ** 2]
        for scope, mask in dict(
            all=event, equal=event & (counts[:, 0] == counts[:, 1]), multi=event & (counts.min(1) > 1)
        ).items():
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                split,
                losses,
                [
                    ("range", "base"),
                    ("motion", "range"),
                    ("view", "motion"),
                    ("view", "lag"),
                    ("view", "swap"),
                    ("support", "view"),
                    ("action", "support"),
                    ("action", "wrong"),
                ],
                ["miss", "directed", "side"],
            )
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                split,
                turns,
                [
                    ("motion", "team"),
                    ("pair", "motion"),
                    ("range", "pair"),
                    ("sight", "range"),
                    ("support", "sight"),
                    ("support", "wrong"),
                    ("support", "stale"),
                    ("both", "support"),
                    ("action", "support"),
                ],
                ["known", "unknown"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespurjudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

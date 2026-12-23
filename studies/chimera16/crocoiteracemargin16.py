"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiteracefire16 import FILE as FIRE
from crocoiteracelaw16 import BITS, FILE, truth
from crocoiteracescore16 import curves, project, score
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets


def main():
    z = sample()
    d = development()[0]
    b, units, free, lag = setup(z)
    keep = cohort(z)[eligible(z)]
    x = updated(d, z)[cohort(z)]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    code = targets(z)[keep].argmax(1).clip(0, 2)
    margin = MARGIN[deaths(z)][keep]
    live, long = truth(z, b, lag)
    dead = BITS[long]
    outcome = np.column_stack([(dead[:, :5] == live[:, :5]).all(1), (dead[:, 5:] == live[:, 5:]).all(1)])
    assert np.array_equal(outcome[:, 1], (y > 0) & (z["remaining"][cohort(z)] <= 784) & np.isinf(lag))
    outside = live & (np.arange(10) != b["i"][:, None]) & (np.arange(10) != b["j"][:, None])
    actors = live & ~outside
    rows = []
    with np.load(FILE) as net, np.load(FIRE) as fire, np.load(CHAIN) as f, np.load(LAW) as h:
        for key in b:
            np.testing.assert_array_equal(net[key], b[key])
            for bank in (f, h):
                np.testing.assert_array_equal(bank[key][keep], b[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][keep, :11] * cost).sum(1)
            v = branch(x, y, sign, code, 3, cv)
            a = f[split + "_full"][keep]
            trade = (np.c_[a[:, :2], a[:, 2:].sum(1)] * v).sum(1)
            prior = (all_players + trade) / 2
            bank = curves(net, b, split)
            other = curves(fire, b, split)
            obs = np.eye(11)[MARGIN[long].astype(int) + 5]
            prices, _ = price(x, y, MARGIN[long], cv)
            law = {}
            win = {"prior": prior, "direct": direct, "short": all_players}
            clear = {
                k: ((project(p, 2)[:, 2] - outcome[:, 1]) ** 2)[:, None] for k, p in other.items() if p.shape[1] > 1
            }
            for k, p in bank.items():
                err = (p[:, 11:21] - dead) ** 2
                sweep = (p[:, 21:23] - outcome) ** 2
                law[k] = np.c_[
                    p[:, -1],
                    ((p[:, :11] - obs) ** 2).sum(1),
                    (err * actors).sum(1) / 2,
                    (err * outside).sum(1) / outside.sum(1).clip(1),
                    sweep,
                ]
                clear["graph_" + k] = sweep[:, 1:]
                pred = (p[:, :11] * prices).sum(1)
                win[k] = pred
                win[k + "_mix"] = (pred + prior) / 2
            score(
                rows,
                d,
                units,
                split,
                "joint",
                law,
                ["joint", "margin", "actors", "outside", "ct_clear", "t_clear"],
                "full",
            )
            score(rows, d, units, split, "sweep", clear, ["t_clear"], "graph_full")
            score(
                rows, d, units, split, "value", {k: ((p - y) ** 2)[:, None] for k, p in win.items()}, ["win"], "prior"
            )
            print(
                split,
                {k: round(float(units["round"][1](((p - y) ** 2)[:, None]).mean()), 7) for k, p in win.items()},
                flush=True,
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracemargin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

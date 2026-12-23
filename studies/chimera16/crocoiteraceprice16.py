"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiteracefire16 import FILE as FIRE
from crocoiteracenet16 import FILE, labels, project
from crocoiteracescore16 import curves, score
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
    t = labels(d, z, b, lag)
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
            extra = curves(fire, b, split)
            for k in ("full", "distance", "stale", "wrong", "mean", "still"):
                bank["fire_" + k] = extra[k]
            pred = dict(prior=prior, direct=direct, trade=trade, margin=all_players)
            for horizon in (1, 2, 3):
                outcome = project(np.eye(14)[t], horizon).argmax(1)
                w = branch(x, y, np.ones(len(y)), outcome, 4, cv)
                w[:, 1:3] = [0, 1]
                for k, p in bank.items():
                    if k in ("direct", "both", "flat"):
                        continue
                    mix = (w * project(p, horizon)).sum(1)
                    if horizon == 2:
                        pred[k] = mix
                        pred[k + "_avg"] = (prior + mix) / 2
                    if horizon == 2 or k in ("full", "fire_full", "base"):
                        pred[k + "_" + str(horizon)] = (prior + mix - direct).clip(0, 1)
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            score(rows, d, units, split, "round", loss, ["win"], "prior")
            print(
                split,
                sorted((round(float(units["round"][1](v).mean()), 7), k) for k, v in loss.items())[:6],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteraceprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

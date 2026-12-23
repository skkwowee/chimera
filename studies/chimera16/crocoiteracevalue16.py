"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiteraceearly16 import FILE, labels, project
from crocoiteracenet16 import FILE as OLD
from crocoiteracenet16 import project as original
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
    with np.load(FILE) as net, np.load(OLD) as old, np.load(CHAIN) as f, np.load(LAW) as h:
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
            previous = curves(old, b, split)
            pred = dict(prior=prior, direct=direct)
            for horizon in (1, 2, 3, 4):
                outcome = project(np.eye(13)[t], horizon).argmax(1)
                w = branch(x, y, np.ones(len(y)), outcome, 4, cv)
                w[:, 1:3] = [0, 1]
                ps = {k: project(p, horizon) for k, p in bank.items() if k != "flat"}
                if horizon == 3:
                    ps["flat"] = bank["flat"][:, :4]
                    ps["tree"] = original(previous["base"], 1)
                    ps["pool"] = (ps["tree"] + ps["base"] + ps["repeat"]) / 3
                    ps["seeds"] = (ps["base"] + ps["repeat"]) / 2
                for k, p in ps.items():
                    if horizon != 3 and k not in ("base", "repeat", "full"):
                        continue
                    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                    mix = (w * p).sum(1)
                    pred[k + "_" + str(2**horizon if horizon < 4 else 12)] = (prior + mix - direct).clip(0, 1)
                    if horizon == 3 and k in ("tree", "base", "pool"):
                        pred[k + "_price"] = mix
                        for j, name in enumerate(("plant", "ct", "t")):
                            pred[k + "_" + name] = (prior + p[:, j] * (w[:, j] - w[:, 3]) + w[:, 3] - direct).clip(0, 1)
                if horizon == 3:
                    err = {}
                    for k, p in ps.items():
                        diff = (p - np.eye(4)[outcome]) ** 2
                        err[k] = np.c_[diff, diff.sum(1)]
                    score(rows, d, units, split, "event", err, ["plant", "ct", "t", "open", "sum"], "tree")
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            score(rows, d, units, split, "value", loss, ["win"], "prior")
            print(
                split,
                {k: round(float(units["round"][1](v).mean()), 7) for k, v in loss.items() if k.endswith("_8")},
                flush=True,
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

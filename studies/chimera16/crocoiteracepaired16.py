"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiteracematch16 import FILE, labels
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
            outcome = original(np.eye(14)[t], 1).argmax(1)
            w = branch(x, y, np.ones(len(y)), outcome, 4, cv)
            w[:, 1:3] = [0, 1]
            win = dict(prior=prior, direct=bank["direct"][:, 0])
            bank["tree"] = previous["base"]
            bank["pool"] = (bank["tree"] + bank["repeat"]) / 2
            bank["muted"] = (bank["grouped"] + bank["grouped_repeat"]) / 2
            err = {}
            for k, p in bank.items():
                if k == "direct":
                    continue
                ps = original(p, 1)
                mix = (w * ps).sum(1)
                win[k] = (prior + mix - direct).clip(0, 1)
                if k in ("tree", "repeat", "pool"):
                    win[k + "_raw"] = p[:, 1::2].sum(1)
                diff = (ps - np.eye(4)[outcome]) ** 2
                err[k] = np.c_[diff, diff.sum(1)]
            score(rows, d, units, split, "event", err, ["plant", "ct", "t", "open", "sum"], "pool")
            loss = {k: ((p - y) ** 2)[:, None] for k, p in win.items()}
            for ref in ("prior", "pool", "direct"):
                score(rows, d, units, split, "value_" + ref, loss, ["win"], ref)
            print(split, {k: round(float(units["round"][1](v).mean()), 7) for k, v in loss.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracepaired.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

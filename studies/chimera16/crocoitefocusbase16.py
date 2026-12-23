"""Reprice combat and objective branches on the same development cohort."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitemapscore16 import plans, setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiteracematch16 import FILE, labels
from crocoiteracenet16 import FILE as OLD
from crocoiteracenet16 import project as original
from crocoiteracescore16 import curves
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets

BASE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefocusbase-value-local.npz"


def scopes(d, b):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, hp = f["events"].T
    damage = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (hp > 0)

    def head(mask):
        first = np.full(len(d), np.inf)
        np.minimum.at(first, r[mask], t[mask])
        return first[b["r"]]

    first = head(damage)
    shot = head(damage & (gun == 1))
    basic = plans(b, np.ones(len(first), bool))
    return dict(
        round=basic["round"],
        first=basic["first"],
        damage=plans(b, first == b["t"])["round"],
        gun=plans(b, shot == b["t"])["round"],
        after=plans(b, first < b["t"])["round"],
    )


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
    save = dict(b)
    units = scopes(d, b)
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
            a2 = branch(x, y, np.ones(len(y)), (outcome == 0).astype(int), 2, (cv[0] & np.isin(outcome, [0, 3]), cv[1]))
            clean = np.c_[a2[:, 1], np.zeros(len(y)), np.ones(len(y)), a2[:, 0]]
            p = original((previous["base"] + bank["repeat"]) / 2, 1)
            mix = (w * p).sum(1)
            pred = dict(
                prior=prior,
                linear=direct,
                tree=(prior + mix - direct).clip(0, 1),
                clean=(prior + (p * clean).sum(1) - direct).clip(0, 1),
                priced=mix,
            )
            for k, val in dict(**pred, w=w, clean_cost=clean, p=p, trade=trade, margin=all_players).items():
                save[split + "_" + k] = val
            for scope, (r, reduce) in units.items():
                for k, val in pred.items():
                    err = reduce(np.c_[val, y, (val - y) ** 2])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            design=k,
                            n=len(r),
                            forecast=err[:, 0].mean(),
                            target=err[:, 1].mean(),
                            brier=err[:, 2].mean(),
                        )
                    )
            print(split, flush=True)
    np.savez(BASE, **save)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusbase.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

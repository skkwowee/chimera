"""Development follow-up after inspecting first vs later landmarks.
Use only earlier eligible ticks to switch between path estimators."""

import numpy as np
import pandas as pd
from crocoitepinchmix16 import combine
from crocoitepinchpool16 import FILE as ORIGINAL
from crocoitepinchrep16 import FILE
from crocoitepinchscore16 import OUT, PRIOR, decode, development, project, sample, score, truth, units
from crocoitepinchtime16 import FILE as BOARD
from crocoitepinchvalue16 import FILE as TABLE
from crocoitepinchvalue16 import price


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(ORIGINAL) as base,
        np.load(PRIOR) as old,
        np.load(BOARD) as board,
        np.load(TABLE) as a,
    ):
        s = f["s"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s]
        first = np.full(len(ids), 10**9)
        np.minimum.at(first, r, tick)
        later = tick > first[r]
        groups = units(dict(r=ids), r, dict(all=s >= 0, after=later, opening=~later))
        y = truth(f)["path"]
        win = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            local = project((f[key + "local"].astype(float) + base[key + "local"]) / 2, f["feed"])["path"]
            shared = project(board[key + "board"].astype(float), f["feed"])["path"]
            prior = decode(old[key + "both"].astype(float))
            choices = dict(prior=prior)
            for k, p in (("local", local), ("board", shared)):
                for name, v in combine(prior, p).items():
                    if name in ("mean", "halfstart"):
                        choices[k + name] = np.where(later[:, None], v, prior)
            costs = {}
            for k, p in choices.items():
                odds = price(a[split], p, a["illegal"])
                costs[k] = np.c_[
                    ((p - y) ** 2).sum(1), (odds - win) ** 2, -np.log(np.where(win, odds, 1 - odds).clip(1e-9))
                ]
            score(rows, d, groups, split, "stage", costs, ["path", "win", "log"], "prior")
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchstage.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

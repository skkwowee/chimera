"""Pair each seed in Glance and Pinch. Compare matched model counts
and identical averaging weights. Reuse the same win pricing."""

import numpy as np
import pandas as pd
from crocoitepinchmix16 import combine
from crocoitepinchpool16 import FILE as ORIGINAL
from crocoitepinchrep16 import FILE as ALT
from crocoitepinchscore16 import OUT, PRIOR, decode, development, plan, project, sample, score, truth
from crocoitepinchtime16 import FILE as BOARD
from crocoitepinchvalue16 import FILE as TABLE
from crocoitepinchvalue16 import price
from crocoiteriposteseeds16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as seeds,
        np.load(ORIGINAL) as base,
        np.load(PRIOR) as old,
        np.load(BOARD) as board,
        np.load(TABLE) as a,
        np.load(ALT) as f,
    ):
        for b in (old, base, a, board, seeds):
            np.testing.assert_array_equal(f["s"], b["s"])
        groups = plan(z, f)
        y = truth(f)["path"]
        win = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            prior = decode(old[key + "both"].astype(float))
            one, two = [decode(seeds[key + str(i)].astype(float)) for i in (729, 1103)]
            choices = {
                "single": prior,
                "base": 0.5 * prior + 0.25 * (one + two),
                "even": (prior + one + two) / 3,
                "seed": 0.5 * (one + two),
            }
            for mode in ("local", "global", "wrong"):
                v = project((f[key + mode].astype(float) + base[key + mode]) / 2, f["feed"])["path"]
                choices[mode] = 0.5 * (prior + v)
                choices[mode + "even"] = (prior + 2 * v) / 3
                choices[mode + "start"] = combine(prior, v)["halfstart"]
                choices[mode + "pure"] = v
            choices["seedstart"] = combine(prior, choices["seed"])["halfstart"]
            choices["board"] = combine(prior, project(board[key + "board"].astype(float), f["feed"])["path"])[
                "halfstart"
            ]
            costs = {}
            for k, p in choices.items():
                odds = price(a[split], p, a["illegal"])
                costs[k] = np.c_[
                    ((p - y) ** 2).sum(1), (odds - win) ** 2, -np.log(np.where(win, odds, 1 - odds).clip(1e-9))
                ]
            for ref in ("base", "seedstart", "even", "global"):
                score(
                    rows,
                    d,
                    {k: groups[k] for k in ("all", "first")},
                    split,
                    "match",
                    costs,
                    ["path", "win", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteripostematch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

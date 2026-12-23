"""First spectator cues for any contact, or first contact after 32 ticks.
The early-contact error is counted explicitly."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE as DATA
from crocoiteeuclaseclockrates16 import CAL, FILE, OLD, OUT, PAIR, PAIRS, POOL, predictions


def main():
    rows = []
    with (
        np.load(FILE) as f,
        np.load(PAIRS) as a,
        np.load(PAIR) as p,
        np.load(OLD) as old,
        np.load(POOL) as b,
        np.load(CAL) as cal,
        np.load(DATA) as grid,
    ):
        n = len(np.unique(grid["q"]))
        q, j = a["q"], a["j"]
        lag = a["hit_ally"].min(1)
        hidden = ~a["support"][:, :, 0].any(1)
        for split in ("strict", "teams", "maps"):
            pp = predictions(a, f, p, b, old, cal, split)
            for mode in ("joint", "scale", "uncal", "history", "mute", "balanced", "dilute", "subtract", "flat"):
                x = pp[mode]
                for scope, keep in dict(all=q >= 0, hidden=hidden).items():
                    for goal, cuts in dict(any=(0.3, 0.45, 0.6), late=(0.08, 0.1, 0.15, 0.2)).items():
                        mass = x.sum(2) if goal == "any" else x[:, :, 1]
                        prob = mass.sum(1)
                        order = np.lexsort((a["rival"], a["actor"], -prob, j, q))
                        for cut in cuts:
                            ids = order[keep[order] & (prob[order] >= cut)]
                            if not len(ids):
                                continue
                            ids = ids[np.unique(q[ids], return_index=True)[1]]
                            early = lag[ids] <= 32
                            miss = lag[ids] > 64
                            good = ~miss if goal == "any" else ~miss & ~early
                            hit = ids[good]
                            name = mass[hit].argmax(1)
                            right = a["hit_ally"][hit, name] == lag[hit]
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    scope=scope,
                                    goal=goal,
                                    cut=cut,
                                    n=len(ids),
                                    coverage=len(ids) / n,
                                    mean=prob[ids].mean(),
                                    observed=good.mean(),
                                    hits=len(hit),
                                    early=early.sum(),
                                    miss=miss.sum(),
                                    false_alarm=len(ids) - len(hit),
                                    named=right.sum(),
                                    median_seconds=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                                    over_half=(lag[hit] > 32).sum(),
                                    survive=(a["actor_y"][hit, 1] == 0).sum(),
                                )
                            )
                            if (
                                split == "strict"
                                and mode == "balanced"
                                and scope == "all"
                                and goal == "late"
                                and cut == 0.15
                            ):
                                for i in np.r_[hit[:3], ids[early][:2], ids[miss][:2]]:
                                    print(
                                        prob[i],
                                        lag[i],
                                        a["hit_enemy"][i],
                                        a["kill_enemy"][i],
                                        a["actor_y"][i, 1],
                                        hidden[i],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockwatch.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

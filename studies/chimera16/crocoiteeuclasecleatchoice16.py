"""Among multiple covered directions for one player, which would a replay editor show?"""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, relay, store
from crocoiteeuclasequiverscore16 import compare


def masks(n, count):
    age = n["age"]
    return dict(
        all=age > 0,
        first=age == 32,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        early=age <= 320,
        mid=(age > 320) & (age <= 960),
        late=age > 960,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]

    rows = []

    p = read("pair", relay)
    response = read("response", store)
    ix = response["ix"]
    i, j = p["i"][ix], p["j"][ix]
    key = i * 10 + j
    both = np.bincount(key)[key] > 1
    fire = p["fire"][ix]
    step = p["step"][ix]
    turn = p["turn"][ix]
    valid = turn <= 64

    def anygroup(x):
        return np.bincount(key, weights=x)[key] > 0

    for k, _, _ in folds(b, src):
        decisions = {}
        for tag in ["base", "real", "wrong", "step", "shot", "late"]:
            prob = response[k + tag + "turn"]
            order = np.lexsort((p["h"][ix], -prob, key))
            selected = order[np.unique(key[order], return_index=True)[1]]
            decisions[tag] = np.c_[
                ~valid[selected],
                turn[selected] > 32,
                ((turn[selected] >= p["hit"][ix][selected]) | (p["hit"][ix][selected] > 128) | ~valid[selected]),
            ]
        cases = dict(
            all=both,
            cue=both & anygroup(fire | step),
            steps=both & anygroup(step) & ~anygroup(fire),
            shots=both & anygroup(fire),
            disjoint=both & anygroup(fire | step) & anygroup(valid) & anygroup(~valid),
        )
        for scope, eligible in cases.items():
            compare(
                rows,
                d,
                r[i[selected]],
                eligible[selected],
                0,
                scope,
                k[:-1],
                decisions,
                [("real", tag) for tag in decisions if tag != "real"],
                ["miss", "slow", "noFollow"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatchoice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

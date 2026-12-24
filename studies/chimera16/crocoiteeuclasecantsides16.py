"""Which two-second casualty branches improve with finer movement?"""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    from crocoiteeuclasewanelaw16 import S, losses

    obs = losses(f, 128)
    prior = read("team", flint)
    q = read("team", store)
    t, c = S.T
    states = dict(
        none=t + c == 0,
        only_t=(t > 0) & (c == 0),
        only_ct=(c > 0) & (t == 0),
        both=(t * c) > 0,
        multiple=S.max(1) > 1,
        net_t=c > t,
        net_ct=t > c,
    )
    matrix = np.column_stack(list(states.values())).astype(float)
    truth = matrix[obs @ np.array([3, 1])]
    for k, _, _ in folds(b, src):
        err = {
            tag: (prob @ matrix - truth) ** 2
            for tag, prob in [("one", q[k + "one"]), ("eight", prior[k + "both"]), ("four", q[k + "four"])]
        }
        for scope, m in dict(all=r >= 0, multi=count.min(1) > 1, equal=count[:, 0] == count[:, 1]).items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, [("one", "eight"), ("one", "four")], list(states))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantsides.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

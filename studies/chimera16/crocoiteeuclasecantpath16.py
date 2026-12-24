"""Does extrapolation improve with a shorter history or an acceleration term?"""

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

    q = read("model", store)
    prior = read("model", flint)
    s = read("pose", flint)
    i, j, h = s["i"], s["j"], s["h"]
    e = read("events", flint)
    from crocoiteeuclasecantprobe16 import speeds

    velocity = speeds(read("history", store)["x"])

    def mag(tag, v):
        return np.linalg.norm(velocity[tag][i, v], axis=1)

    active = mag("four", j) > 100
    braking = (mag("four", j) < 45) & (mag("past", j) > 100)
    groups = dict(
        all=i >= 0,
        active=active,
        braking=braking,
        enemy=mag("four", h) > 100,
        quiet=(mag("four", j) < 45) & (mag("four", h) < 45),
        equal=count[i, 0] == count[i, 1],
    )
    tasks = dict(open=e["exposure"] <= 64, early=e["exposure"] <= 16, hit=e["hit"] <= 128)
    for k, _, _ in folds(b, src):
        err = {
            name: np.column_stack([(q[k + name + task] - y) ** 2 for task, y in tasks.items()])
            for name in ["one", "two", "four", "old", "trend", "swap", "reverse", "multi", "brake", "fake"]
        }
        err["eight"] = np.column_stack([(prior[k + "both" + task] - y) ** 2 for task, y in tasks.items()])
        tests = [("four", tag) for tag in err if tag != "four"] + [
            ("brake", "multi"),
            ("brake", "fake"),
            ("brake", "eight"),
            ("multi", "eight"),
        ]
        for scope, mask in groups.items():
            compare(rows, d, r[i], mask, 0, scope, k[:-1], err, tests, list(tasks))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantpath.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

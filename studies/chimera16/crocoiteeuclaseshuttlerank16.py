"""Compare conditional CT selection with full forecasts including no attempt."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    s = read("access", store)
    a = read("actor", store)
    gate = read("gate", store)
    r = n["r"]
    i = np.arange(len(r))
    live = s["live"][i]
    candidates = live.sum(1) > 1
    target = s["who"][i, None] == np.arange(5, 10)
    tags = ["route", "space", "pace", "look", "move", "wrong", "gaze", "other", "sound", "fake"]
    tests = [("move", tag) for tag in tags if tag != "move"] + [("sound", "fake"), ("gaze", "other"), ("sound", "gaze")]
    for k, _, _ in folds(b, src):
        for name, task, hit in [("ever", "tap", target.any(1)), ("soon", "soon", s["delay"][i] <= 256)]:
            cond = {}
            full = {}
            for tag in tags:
                p = a[k + name + tag]
                miss = p.argmax(1) + 5 != s["who"][i]
                cond[tag] = np.c_[((p - target) ** 2).sum(1), miss]
                same = gate[k + "move" + task]
                key = tag if tag in ["route", "space", "move", "wrong", "gaze"] else "move"
                joint = gate[k + key + task]
                loss = []
                for prob in [same, joint]:
                    loss.append(((p * prob[:, None] - target * hit[:, None]) ** 2).sum(1) + (prob - hit) ** 2)
                full[tag] = np.column_stack(loss)
            compare(rows, d, r, hit & candidates, 0, name + "given", k[:-1], cond, tests, ["choice", "miss"])
            compare(rows, d, r, i >= 0, 0, name, k[:-1], full, tests, ["common", "joint"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttlerank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

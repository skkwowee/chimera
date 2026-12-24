"""Score exact defuse completion identity and marginal victory, with factorized controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    s = read("access", store)
    q = read("compete", store)
    a = read("actor", store)
    r = n["r"]
    i = np.arange(len(r))
    fin = read("finish", store)["fin"][i]
    won = fin >= 0
    target = np.c_[fin[:, None] == np.arange(5, 10), ~won]
    choice = won & (s["live"][i].sum(1) > 1)
    tags = ["null", "route", "space", "move", "wrong", "gaze", "sound"]
    tests = [(tag, "null") for tag in tags[1:]] + [
        ("move", tag) for tag in ["space", "route", "wrong", "gaze", "sound"]
    ]
    for k, _, warp in forecasts(b, src):
        err = {}
        cond = {}
        for tag in tags:
            p = q[k + tag]
            c = p[:, :5] / p[:, :5].sum(1, keepdims=True)
            role = a[k + "ever" + ("route" if tag == "null" else tag)]
            fact = np.c_[role * (1 - warp[:, None]), warp]
            adj = (warp + p[:, 5] - q[k + "null"][:, 5]).clip(0, 1)
            err[tag] = np.c_[
                ((p - target) ** 2).sum(1), (p[:, 5] - ~won) ** 2, ((fact - target) ** 2).sum(1), (adj - ~won) ** 2
            ]
            cond[tag] = np.c_[((c - target[:, :5]) ** 2).sum(1), ((role - target[:, :5]) ** 2).sum(1)]
        compare(rows, d, r, i >= 0, 0, "all", k[:-1], err, tests, ["joint", "win", "factor", "adjust"])
        compare(rows, d, r, choice, 0, "given", k[:-1], cond, tests, ["choice", "starter"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttleterminal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

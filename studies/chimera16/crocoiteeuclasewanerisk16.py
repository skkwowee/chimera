"""Fit shared per-slot loss risk and combine the ten survival forecasts."""

import numpy as np
from crocoiteeuclasewanelaw16 import data, folds, predict, read, store


def options(s):
    move = np.c_[s["base"], s["move"]]
    view = np.c_[move, s["sight"]]
    return dict(
        move=move,
        view=view,
        swap=np.c_[move, s["swap"]],
        lag=np.c_[move, s["lag"]],
        wound=np.c_[view, s["loss"]],
        history=np.c_[view, s["loss"], s["history"]],
        fake=np.c_[view, s["loss"], s["fake"]],
    )


def joint(p):
    team = p.reshape(-1, 2, 5)
    quiet = (1 - team).prod(2)
    one = np.zeros_like(quiet)
    for h in range(5):
        one += team[:, :, h] * (1 - np.delete(team, h, axis=2)).prod(2)
    marg = np.stack([quiet, one, (1 - quiet - one).clip(0)], 2)
    law = (marg[:, 0, :, None] * marg[:, 1, None, :]).reshape(-1, 9)
    np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
    return law


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("slot", store)
    i, v = s["i"], s["v"]
    out = {}
    for tag, x in options(s).items():
        for k, tr, te in folds(b, src):
            prob = predict(x, s["delay"] <= 128, tr[:, i], te[i], 300)
            p = np.zeros_like(f["live"], float)
            p[i, v] = prob
            out[k + tag] = p
            out[k + tag + "law"] = joint(p)
        print(tag)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()

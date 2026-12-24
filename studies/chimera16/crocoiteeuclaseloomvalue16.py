"""At each observed death price the trade before another kill by the same shooter."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaseloommodel16 import data, folds, options, predict, read, store
from scipy.special import expit


def team(z, p, m, n):
    u = p["u"]
    row = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    np.testing.assert_array_equal(u[row], np.arange(len(row)))
    for tag, x in options(z, p, m, n):
        if tag not in ("gap", "path", "aim", "arc", "wrong", "stale", "cue"):
            continue
        # Invariant side, roster, time, and killer summaries.
        common = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
        varying = np.delete(x, common, axis=1)
        mx = np.maximum.reduceat(varying, row)
        mn = np.minimum.reduceat(varying, row)
        yield tag, np.c_[x[row][:, common], mx, mn]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    p = read("pair", store)
    m = read("probe", store)
    i = z["i"]
    side = z["h"] // 5
    y = np.where(side == 0, b["win"][src[i]], 1 - b["win"][src[i]])
    trade = (p["kill"] <= 128) & (p["kill"] < p["repeat"])
    repeat = (p["repeat"] <= 128) & (p["repeat"] < p["kill"])
    damage = p["damage"] <= 64
    out = dict(win=y, trade=trade, repeat=repeat, damage=damage)
    for tag, x in team(z, p, m, n):
        for k, tr, te in folds(b, src):
            mask = tr[:, i]
            fold = te[i]
            key = k + tag
            for task, target in [("win", y), ("trade", trade), ("repeat", repeat), ("damage", damage)]:
                out[key + task] = predict(x, target, mask, fold, 70)
            w = fit(np.c_[x, trade, repeat], y, mask, 70)[fold]
            off = w[:, 0] + (x * w[:, 1:-2]).sum(1)
            val = expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 0], [0, 0, 1]]))
            t = out[key + "trade"]
            v = predict(x, repeat, mask & ~trade, fold, 70) * (1 - t)
            out[key + "mix"] = (np.c_[1 - t - v, t, v] * val).sum(1)
        print(tag)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()

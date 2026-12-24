"""One row per player-read with competing directions and a no-break outcome."""

import numpy as np
from crocoiteeuclasecleatcount16 import folds, predict
from crocoiteeuclasevanesector16 import data, read, relay, store


def summary(n, p, s):
    i, j = s["i"], s["j"]
    group, first, rev = np.unique(i * 10 + j, return_index=True, return_inverse=True)
    ix = s["ix"]
    sign = s["sign"]
    positive = sign > 0

    def pool(x):
        z = np.zeros((len(first), 2, x.shape[1]))
        np.maximum.at(z, (rev, positive.astype(int)), x)
        return z

    def sides(x):
        z = pool(x)
        return np.c_[z.sum(1), z[:, 1] - z[:, 0]]

    def hit(x):
        return pool(x[:, None])[:, :, 0] > 0

    geom = p["basic"][ix]
    near = np.exp(-p["dist"][ix] / 850)
    easy = np.exp(-abs(s["angle"]) / 45)
    dist = sides(np.c_[np.ones(len(ix)), near, easy, near * easy, p["covered"][ix], geom[:, 14], geom[:, 9]])
    move = s["movement"][first]
    change = move[:, 2:5] * sign[first, None]
    x = np.c_[dist, geom[first][:, [0, 1, 10, 11, 13]], p["block"][ix[first], :2], p["totals"][ix[first]]]
    m = np.c_[x, change, abs(change), move[:, 8], move[:, 9] * sign[first], sides(p["motion"][ix][:, [0, 3]])]
    report = s["report"]

    def channels(a):
        step, shot, own, team = a.any(1).T
        old = a[:, 0].any(1)
        recent = a[:, 1].any(1)
        return sides(np.c_[step, shot, own, team, near * step, near * shot, near * old, near * recent])

    out = dict(
        i=i[first],
        j=j[first],
        ix=first,
        rev=rev,
        change=change,
        both=s["both"][first],
        fire=hit(p["fire"][ix]),
        step=hit(p["step"][ix]),
        tight=hit((abs(s["angle"]) >= 20) & (abs(s["angle"]) <= 120)).all(1),
    )
    for d in ["10", "15", "25"]:
        out["d" + d] = s["d" + d][first] * sign[first]
        out["t" + d] = s["t" + d][first]
    designs = dict(geometry=x, motion=m, real=np.c_[m, channels(report)], wrong=np.c_[m, channels(s["wrong"])])
    for name, col in [("step", 0), ("shot", 1)]:
        fake = report.copy()
        fake[:, :, col] = s["wrong"][:, :, col]
        designs[name] = np.c_[m, channels(fake)]
    return out, designs


def main():
    b, d, src, n, f, a, count, route = data()
    out, designs = summary(n, read("pair", relay), read("sector", store))
    i = out["i"]
    print(len(i), out["both"].sum())
    for tag, x in designs.items():
        for d in ["15", "10", "25"] if tag in ["motion", "real"] else ["15"]:
            y = out["d" + d]
            for k, tr, te in folds(b, src):
                turn = predict(x, y != 0, tr[:, i], te[i], 250)
                pos = predict(x, y > 0, tr[:, i] & (y != 0), te[i], 250)
                out[k + tag + d] = np.c_[1 - turn, turn * (1 - pos), turn * pos, pos]
        print(tag)
    np.savez(store("model"), **out)


if __name__ == "__main__":
    main()

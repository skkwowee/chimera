"""Predict future orientation changes or hits using half-second cue histories. Rotate emissions only."""

import numpy as np
from crocoiteeuclasecleatcount16 import data, folds, predict, read, relay, store


def inputs(p, s):
    near = np.exp(-p["dist"] / 850)[:, None]
    # Includes movement toward fixed bearings in each quarter and all-team reports.
    x = np.c_[
        p["basic"][:, [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]],
        p["motion"][:, [0, 3, 6, 7, 10]],
        p["block"][:, [0, 1, 3]],
        s["control"],
    ]
    report = s["report"]
    fake = s["wrong"]

    def pair(r):
        step, shot, hit, ally = r.T
        return np.c_[step, shot, hit, ally, near * step[:, None], near * shot[:, None]]

    def sequence(r):
        old = pair(r[:, 0])
        recent = pair(r[:, 1])
        return np.c_[old, recent, old[:, :4] * s["now"][:, None]]

    yield "base", x
    yield "early", np.c_[x, pair(report[:, 0])]
    yield "late", np.c_[x, pair(report[:, 1])]
    yield "real", np.c_[x, sequence(report)]
    yield "wrong", np.c_[x, sequence(fake)]
    for name, j in [("step", 0), ("shot", 1)]:
        rotated = report.copy()
        rotated[:, :, j] = fake[:, :, j]
        yield name, np.c_[x, sequence(rotated)]


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("pair", relay)
    s = read("cue", store)
    ix = np.flatnonzero(p["hidden"] & ~p["missing"])
    out = dict(ix=ix)
    i = p["i"][ix]
    for name, x in inputs(p, s):
        for k, tr, te in folds(b, src):
            for label, mask in [("turn", p["turn"] <= 64), ("hit", p["hit"] <= 128)]:
                if label == "hit" and name not in ("base", "real", "wrong"):
                    continue
                out[k + name + label] = predict(x[ix], mask[ix], tr[:, i], te[i], 350)
        print(name)
    np.savez(store("response"), **out)


if __name__ == "__main__":
    main()

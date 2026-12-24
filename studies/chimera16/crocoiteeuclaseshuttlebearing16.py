"""Separate current gaze from pitch, stale, rotated and exchanged vector controls at fixed positions."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseshuttleactor16 import gpu, softmax, solve, weave
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", weave)
    s = read("access", store)
    ref = read("actor", store)
    gate = read("gate", store)
    bomb = np.vstack([n["bomb"], read("expand", warp)["bomb"]])
    x = h["x"]
    live = s["live"]
    gaze = axis(x[:, -1])
    other = rotate(x[:, -1, :, 0] > 0)
    direction = unit(bomb[:, None] - x[:, -1, :, 2:5] - [0, 0, 55])

    def focus(v):
        return np.exp(-project(v, direction) / 25)[:, 5:]

    now = focus(gaze)
    np.testing.assert_allclose(now, s["rates"][:, :, 4])
    candidates = dict(
        now=now,
        old=focus(axis(x[:, 0])),
        wrong=focus(gaze[np.arange(len(x))[:, None], other]),
        right=focus(gaze[:, :, [1, 0, 2]] * [1, -1, 1]),
        pitch=-gaze[:, 5:, 2],
    )
    target = s["who"][:, None] == np.arange(5, 10)
    hit = s["delay"] <= 256
    mask = hit & (live.sum(1) > 1)
    i = np.flatnonzero(mask)
    r = h["r"]
    N = len(src)
    for k, tr, te in folds(b, h["src"]):
        weights = tr[:, i] / np.bincount(r)[r[i]]
        weights *= 500 / weights.sum(1, keepdims=True)
        err = {}
        for tag, v in candidates.items():
            z = np.dstack([s["stat"], v, v * s["stat"][:, :, 2]])
            w = np.vstack(
                [
                    solve(gpu(z[i]), gpu(live[i]).bool(), gpu(target[i]), part)
                    for part in np.array_split(weights, (len(weights) + 15) // 16)
                ]
            )
            score = np.einsum("ijk,ik->ij", z[:N], w[te[:N]])
            p = softmax(np.where(live[:N], score, -np.inf), axis=1)
            if tag == "now":
                np.testing.assert_allclose(p, ref[k + "soonlook"], atol=1e-7)
            err[tag] = p
        err["space"] = ref[k + "soonspace"]
        tests = [("now", tag) for tag in err if tag != "now"]
        cond = {tag: ((p - target[:N]) ** 2).sum(1, keepdims=True) for tag, p in err.items()}
        prob = gate[k + "movesoon"][:, None]
        full = {
            tag: ((prob * p - (target[:N] & hit[:N, None])) ** 2).sum(1, keepdims=True) + (prob - hit[:N, None]) ** 2
            for tag, p in err.items()
        }
        compare(rows, d, r[:N], mask[:N], 0, "given", k[:-1], cond, tests, ["choice"])
        compare(rows, d, r[:N], r[:N] >= 0, 0, "all", k[:-1], full, tests, ["joint"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttlebearing.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

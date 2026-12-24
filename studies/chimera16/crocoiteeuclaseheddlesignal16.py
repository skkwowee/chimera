"""Gaze and report history around the leading CT. Compare frame and round weighting."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis
from crocoiteeuclaseheddlefocus16 import data, design, folds, learn, project, read, relay, setup, store, unit, warp


def histories(n, g):
    extra = read("expand", warp)
    a = read("ray", relay)
    b = read("ray", warp)

    def cat(k):
        return np.concatenate([a[k], b[k]])

    x = np.concatenate([n["x"], extra["x"]]).astype(float)
    cues = np.concatenate([n["cue"], extra["cue"]])
    i = np.arange(len(x))
    j = g["j"]
    other = np.where(g["off"].any(1), 5 + g["off"].argmax(1), j)

    def pair(who, v):
        return np.stack([v[i, :, who][:, :5], v[i, who, :5]], 1)

    def direction(t):
        eye = x[:, t, :, 2:5].copy()
        eye[:, :, 2] += 64 - 18 * x[:, t, :, 7]
        target = x[:, t, :, 2:5].copy()
        target[:, :, 2] += 45 - 14 * x[:, t, :, 7]
        return unit(target[:, None] - eye[:, :, None])

    def err(t, u):
        return project(axis(x[:, t])[:, :, None], direction(u))

    legal = g["live"][:, None, :5]

    def focus(who, v, lag="0"):
        clear = cat("wall" + lag) & ~cat("smoke" + lag)
        return pair(who, np.exp(-v / 15) * clear * (1 - cat("flash" + lag)[:, :, None] / 2).clip(0, 1)) * legal

    now = focus(j, cat("angle0"))
    old = focus(j, cat("angle32"), "32")
    fixed = focus(j, err(0, -1))
    moved = focus(j, err(-1, 0))

    def peak(v):
        return v.max(2)

    yield "now", peak(now)
    yield "other", peak(focus(other, cat("angle0")))
    yield "old", peak(old)
    yield "fixed", peak(fixed)
    yield "moved", peak(moved)
    yield "both", np.c_[peak(now), peak(old), peak(np.minimum(now, old))]
    yield "turn", np.c_[peak(now), peak((now - fixed).clip(0)), peak((now - moved).clip(0))]

    def reports(who):
        vals = []
        for c in [0, 1]:
            z = cues[:, :16, :, c].any(1)
            own = z[i, who]
            enemy = z[:, :5] & legal[:, 0]
            vals.extend([own, enemy.any(1), (peak(now * enemy[:, None]))[:, 1], peak(now)[:, 0] * own])
        return np.column_stack(vals)

    yield "report", np.c_[peak(now), reports(j)]
    yield "swap", np.c_[peak(now), reports(other)]


def main():
    b, d, src, n, f, a, count, route = data()
    at, source, r, y, train, test = setup(b, d, src, n, f, a)
    g = read("grid", store)
    death = g["delay"][np.arange(len(r)), g["j"]] <= 128
    out = {}
    ref = read("focus", store)
    rich = train["rich"]
    duel = dict(design(g, rich))["duel"]
    for tag, z in histories(n, g):
        x = np.c_[rich, z]
        for k, tr, te in folds(b, source):
            for task, target in [("win", y), ("death", death)]:
                p = learn(x, target, r, tr, te[: len(src)], x[: len(src)])
                out[k + tag + task] = p
                if tag == "now":
                    np.testing.assert_allclose(p, ref[k + "pressure" + task], atol=1e-6)
            if tag in ("now", "both", "report"):
                out[k + tag + "frame"] = learn(x, death, np.arange(len(r)), tr, te[: len(src)], x[: len(src)])
            if tag == "now":
                out[k + "duelframe"] = learn(duel, death, np.arange(len(r)), tr, te[: len(src)], duel[: len(src)])
        print(tag, flush=True)
    np.savez(store("signal"), **out)


if __name__ == "__main__":
    main()

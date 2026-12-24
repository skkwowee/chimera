"""Probe whether a teammate holding an angle matters beyond attacker reach and aim at the bomb."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaseweftguard16 import data, designs, folds, predict, read, store
from scipy.special import expit


def race(o, q, s):
    x = dict(designs(o, q, s))
    ix = np.where(o["actual"])[0]
    j = o["j"][ix]
    state = o["x"][ix, 32]
    live = state[:, :5, 0] > 0
    deadline = np.where(o["kit"][ix, j], 5.0, 10.0)
    bomb = o["bomb"][ix, None]
    dist = np.linalg.norm(state[:, :5, 2:5] - bomb, axis=2)
    past = np.linalg.norm(o["x"][ix, 16, :5, 2:5] - bomb, axis=2)
    speed = ((past - dist) * 4).clip(-250, 250)
    clock = 41 - o["age"][ix] / 64
    margin = clock - deadline
    # A geometric approach proxy, no inference about feasible navigation.
    reach = np.where(live, deadline[:, None] - dist / 230, -20).max(1)
    close = (live * np.exp(-dist / 500)).max(1)
    fast = (live * np.exp(-dist / 500) * (speed / 250).clip(0, 1)).max(1)
    turning = (live * np.exp(-q["angle0"][ix, :5, j] / 20)).max(1)
    control = np.c_[x["line"], reach / 5, close, fast, turning, margin.clip(-1, 1), margin <= 1, deadline / 10]
    yield "control", control
    for tag in ["aim", "rotate", "defuser", "lag"]:
        yield tag, np.c_[control, x[tag][:, -2:]]
    yield "access", np.c_[control, x["aim"][:, -2]]
    yield "focus", np.c_[control, x["aim"][:, -1]]
    yield "urgent", np.c_[control, x["aim"][:, -2:], x["aim"][:, -1] * (margin <= 2)]


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", store)
    q = read("ray", store)
    s = read("answer", store)
    z = read("probe", store)
    ix = z["actual"]
    out = {}
    for tag, x in race(o, q, s):
        for k, tr, te in folds(b, o["src"][ix]):
            for task in ["hold", "win"]:
                out[k + tag + task] = predict(x, z[task], tr, te, 20)
            w = fit(np.c_[x, z["hold"]], z["win"], tr, 20)[te]
            prob = out[k + tag + "hold"]
            off = w[:, 0] + (x * w[:, 1:-1]).sum(1)
            out[k + tag + "mix"] = expit(off) * (1 - prob) + expit(off + w[:, -1]) * prob
        print(tag)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()

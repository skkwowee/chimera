"""Target-specific post-kill reaction histories, comparing shooter, wrong enemy and stale cues."""

import numpy as np
from crocoiteeuclasebobbinpredict16 import data, folds, predict, read, store
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate


def timeline(o, t, ray, p):
    i, j = t["i"], t["j"]
    x = o["x"].astype(float)

    def aim(time):
        return axis(x[:, time])[i, j]

    def heading(time):
        eye = x[i, time, j, 2:5].copy()
        eye[:, 2] += 64 - 18 * x[i, time, j, 7]
        target = x[i, time, p, 2:5].copy()
        target[:, 2] += 45 - 14 * x[i, time, p, 7]
        return unit(target - eye)

    forward = aim(64)
    fixed = heading(64)

    def obs(lag):
        at = 64 - lag
        key = str(lag)
        seen = (ray["wall" + key] & ~ray["smoke" + key])[i, j, p]
        ready = (1 - ray["flash" + key][i, j] / 2).clip(0, 1)
        err = project(aim(at), heading(at))
        np.testing.assert_allclose(err[t["ally"]], ray["angle" + key][i, j, p][t["ally"]], atol=0.03)
        return np.c_[
            seen * ready,
            np.exp(-err / 15),
            np.exp(-project(aim(at), fixed) / 15),
            np.exp(-project(forward, heading(at)) / 15),
        ]

    return np.stack([obs(lag) for lag in range(64, -1, -8)], axis=1)


def options(o, t, f, ray):
    i, _j, u = t["i"], t["j"], t["u"]
    wrong = rotate(o["live"])[i, u]
    primary = timeline(o, t, ray, u)
    other = timeline(o, t, ray, wrong)
    state = np.c_[f["space"], f["motion"], f["danger"]]
    yield "state", state
    yield "prior", np.c_[state, primary[:, 4, :2]]
    yield "now", np.c_[state, primary[:, -1, :2]]
    yield "alternate", np.c_[state, other[:, -1, :2]]
    yield "gaze", np.c_[state, primary[:, -1, 0], primary[:, 4, 2]]
    yield "position", np.c_[state, primary[:, -1, 0], primary[:, 4, 3]]
    current = np.c_[state, primary[:, -1, :2], primary[:, -1, 0] * primary[:, -1, 1]]
    yield "clear", current

    def history(tl, start):
        block = tl[:, start : start + 5]
        seen = block[:, :, 0]
        err = block[:, :, 1]
        return np.c_[seen.mean(1), (err * seen).mean(1), block[:, :, 2].mean(1), block[:, :, 3].mean(1)]

    yield "sequence", np.c_[current, history(primary, 4)]
    yield "stale", np.c_[current, history(primary, 0)]
    yield "false", np.c_[current, history(other, 4)]
    for tag, p, start in [("cue", u, 33), ("swap", wrong, 33), ("past", u, 1)]:
        event = o["cue"][i, start : start + 32, p]
        yield tag, np.c_[current, event.any(1), event[:, 16:].any(1)]
    yield "self", np.c_[current, f["cue"]]
    yield "damage", np.c_[current, t["report"][:, 1, :4]]


def main():
    b, *_ = data()
    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    ray = read("ray", store)
    i = t["i"]
    keep = t["ally"]
    out = {}
    for tag, x in options(o, t, f, ray):
        for k, tr, te in folds(b, o["src"][i]):
            for name, y in [("reply", t["reply"] <= 96), ("duel", t["duel"] <= 64), ("advance", t["advance"] <= 64)]:
                out[k + tag + name] = predict(x, y, o["r"][i], tr, te, keep)
        print(tag, flush=True)
    np.savez(store("pivot"), **out)


if __name__ == "__main__":
    main()

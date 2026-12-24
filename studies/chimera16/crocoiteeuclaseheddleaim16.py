"""Compare geometry controls and gaze histories while keeping the CT and T pairs fixed."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, read, store, unit, weft
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseweftrace16 import data, folds, predict, race


def options(o, q, s, f):
    base = dict(race(o, q, s))["control"]
    ix = f["ix"]
    yield "base", base
    space = np.c_[base, f["space"]]
    yield "space", space
    for tag in [
        "actual",
        "open",
        "hidden",
        "away",
        "back",
        "hover",
        "held",
        "fixed",
        "early",
        "old",
        "mid",
        "oldaim",
        "oldpos",
        "turn",
        "move",
    ]:
        yield tag, np.c_[space, f[tag]]
    for tag in ["oldaim", "oldpos", "early", "held", "turn", "open"]:
        yield "plus" + tag, np.c_[space, f["actual"], f[tag]]
    x = o["x"][ix, 32].astype(float)
    pos = x[:, :5, 2:5].copy()
    pos[:, :, 2] += 45 - 14 * x[:, :5, 7]
    rays = unit(pos[:, None] - f["eye"][:, :, None])
    gaze = axis(x)
    row = np.arange(len(ix))[:, None]
    who = o["j"][ix]
    live = x[:, :, 0] > 0
    off = live.copy()
    off[row[:, 0], who] = False

    def focus(v):
        angle = project(v[:, :, None], rays)
        return (np.exp(-angle / 15) * f["ability"][:, :, None] * f["legal"]).max((1, 2))

    for tag, idx in [("rotate", rotate(live)[:, 5:]), ("peer", rotate(off)[:, 5:]), ("user", who[:, None])]:
        yield tag, np.c_[space, focus(gaze[row, idx])]
    v = f["aim"]
    for tag, sign in [("left", 1), ("right", -1)]:
        side = v[:, :, [1, 0, 2]] * np.array([-sign, sign, 1])
        yield tag, np.c_[space, focus(side)]


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", weft)
    q = read("ray", weft)
    p = read("probe", weft)
    s = read("answer", weft)
    f = read("field", store)
    out = {}
    for tag, x in options(o, q, s, f):
        for k, tr, te in folds(b, o["src"][f["ix"]]):
            for task in ["hold", "win"]:
                out[k + tag + task] = predict(x, p[task], tr, te, 20)
        print(tag)
    np.savez(store("aim"), **out)


if __name__ == "__main__":
    main()

"""Hold map anchor locations fixed while varying cover, gaze history and enemy information."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, read, store, unit, weft
from crocoiteeuclaseweftrace16 import data, folds, predict, race


def lanes(f, m, old):
    keep = m["keep"]
    danger = m["danger"] & keep
    off = f["off"]
    access = m["line"] & off[:, :, None] & danger[:, None]
    count = danger.sum(1).clip(1)
    aim = f["aim"]
    target = m["points"] + [0, 0, 45.0]
    angle = unit(target[:, None] - f["eye"][:, :, None])
    weight = f["ability"][:, :, None] * access

    def strength(v):
        return np.exp(-project(v[:, :, None], angle) / 15) * weight

    def stats(s):
        best = s.max(1)
        return np.c_[best.max(1), best.sum(1) / count]

    yield "space", np.c_[count / 12, access.any(1).sum(1) / count, (access.sum(1) >= 2).sum(1) / count, off.sum(1)]
    yield "current", stats(strength(aim))
    yield "old", stats(strength(old))
    yield "held", stats(np.minimum(strength(aim), strength(old)))
    yield "left", stats(strength(aim[:, :, [1, 0, 2]] * np.array([-1, 1, 1])))
    yield "right", stats(strength(aim[:, :, [1, 0, 2]] * np.array([1, -1, 1])))
    yield "outward", stats(strength(-f["ref"]))


def options(o, q, s, f, m):
    ix = f["ix"]
    x = o["x"][ix, 32]
    live = x[:, :, 0] > 0
    j = o["j"][ix]
    clock = 41 - o["age"][ix] / 64
    kit = o["kit"][ix, j]
    slack = clock - np.where(kit, 5.0, 10.0)
    ct = np.c_[
        clock / 41,
        kit,
        slack.clip(-5, 8) / 8,
        slack <= 1,
        live.sum(1),
        live[:, 5:].sum(1),
        x[:, 5:, 0].sum(1) / 100,
        x[np.arange(len(ix)), j, 0] / 100,
    ]
    lane = dict(lanes(f, m, axis(o["x"][ix, 0, 5:].astype(float))))
    rich = dict(race(o, q, s))["control"]
    for name, base in [("roster", ct), ("full", rich)]:
        yield name, base
        space = np.c_[base, lane["space"]]
        for tag, val in lane.items():
            yield name + tag, space if tag == "space" else np.c_[space, val]
        yield name + "true", np.c_[space, f["actual"]]
        yield name + "hidden", np.c_[space, f["hidden"]]
        yield name + "both", np.c_[space, lane["current"], f["actual"]]
        yield name + "previous", np.c_[space, lane["current"], f["oldaim"]]


def main():
    b, d, src, n, c, a, count, route = data()
    o = read("tap", weft)
    q = read("ray", weft)
    s = read("answer", weft)
    p = read("probe", weft)
    f = read("field", store)
    m = read("map", store)
    out = {}
    for tag, x in options(o, q, s, f, m):
        for k, tr, te in folds(b, o["src"][f["ix"]]):
            for task in ["hold", "win"]:
                out[k + tag + task] = predict(x, p[task], tr, te, 20)
        print(tag)
    np.savez(store("lane"), **out)


if __name__ == "__main__":
    main()

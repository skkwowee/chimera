"""Directly forecast counts using pooled visibility, aim and movement features on the same reads."""

import numpy as np
from crocoiteeuclasearlesfit16 import data, folds, pairs, path, read, store, weave
from crocoiteeuclaseoxfordpool16 import pop, sat
from crocoiteeuclasewanelaw16 import law, losses


def fields(a, f):
    z = read("field", sat)
    g = read("diagonal", store)
    i = a["i"]
    e, rev, *_ = pairs(a)
    back = np.empty_like(i)
    back[e], back[rev] = rev, e
    sign = a["u"] // 5
    side = 2 * i + sign

    def reduce(x):
        m = np.zeros((2 * len(a["r"]), x.shape[1]))
        np.maximum.at(m, side, x)
        return m.reshape(len(a["r"]), -1)

    focus = f["focus"]
    clear = f["clear"]
    ray = read("ray", pop)
    now = np.c_[f["near"], clear, focus * clear, z["align"][:, -1] * clear[:, None], focus, f["near"] * focus]
    yield "rich", a["rich"]
    x = np.c_[a["rich"], reduce(now)]
    yield "view", x
    for tag, line in [("motion", ray["drift"]), ("wrong", ray["wrong"]), ("lag", read("lag", pop)["lag"])]:
        chance = line.mean(1)
        gaze = chance * focus
        future = reduce(np.c_[chance, gaze, focus * line[:, :2].mean(1), gaze * focus[back], chance * f["near"]])
        yield tag, np.c_[x, future]
        if tag == "motion":
            access = g["line"].mean((1, 2))
            corner = reduce(np.c_[access, access * focus, access * f["near"], access * focus[back]])
            yield "corner", np.c_[x, future, corner]
            for name, idx in [("sound", np.arange(len(i))), ("swap", z["other"])]:
                gun, step = a["cues"][i, :, a["v"][idx]].any(1).T
                yield (
                    name,
                    np.c_[
                        x,
                        future,
                        corner,
                        reduce(
                            np.c_[
                                gun * focus,
                                step * focus,
                                gun * np.maximum(z["delta"], 0),
                                step * np.maximum(z["delta"], 0),
                            ]
                        ),
                    ],
                )


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    field = read("field", pop)
    count = f["live"].reshape(-1, 2, 5).sum(2)
    obs = losses(f, 128)
    out = {}
    for tag, x in fields(a, field):
        for k, tr, te in folds(b, src):
            out[k + tag] = law(x[: len(src)], count, obs, tr, te)
        print(tag, flush=True)
    np.savez(path("direct"), **out)


if __name__ == "__main__":
    main()

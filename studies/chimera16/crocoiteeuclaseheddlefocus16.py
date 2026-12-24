"""Threat to the CT with most time slack and support against the same opponent."""

import numpy as np
from crocoiteeuclaseheddlefield16 import project, read, store, unit
from crocoiteeuclaseheddlelane16 import lanes
from crocoiteeuclasewarpgrow16 import data, folds, setup
from crocoiteeuclasewarpsample16 import learn, relay
from crocoiteeuclasewarpsample16 import store as warp


def design(f, base):
    lane = dict(lanes(f, f, f["old"]))
    i = np.arange(len(f["r"]))
    j = f["j"]
    a = read("ray", relay)
    b = read("ray", warp)

    def cat(k):
        return np.concatenate([a[k], b[k]])

    legal = f["live"][:, :5]
    clear = (cat("wall0") & ~cat("smoke0"))[i, :, j][:, :5]
    threat = np.exp(-cat("angle0")[i, :, j][:, :5] / 15) * legal * (1 - cat("flash0")[:, :5] / 2).clip(0, 1)
    danger = threat * clear
    visible = f["visible"][i, j - 5]
    back = np.exp(-f["actual"][i, j - 5] / 15) * legal * f["ability"][i, j - 5, None]
    pos = unit(f["pos"][:, None] - f["eye"][:, :, None])

    def cover(v):
        return (np.exp(-project(v[:, :, None], pos) / 15) * f["ability"][:, :, None] * f["legal"]).max(1)

    support = cover(f["aim"])
    old = cover(f["old"])
    wrong = cover(f["aim"][:, :, [1, 0, 2]] * np.array([1, -1, 1]))

    def peak(x):
        return x.max(1)

    yield "base", base
    space = np.c_[base, lane["space"]]
    yield "space", space
    for tag in ["current", "old", "right"]:
        yield tag, np.c_[space, lane[tag]]
    yield "actual", np.c_[space, peak(support)]
    yield "prior", np.c_[space, peak(old)]
    core = np.c_[
        base,
        peak(threat),
        peak(danger),
        peak(back),
        peak(back * visible),
        peak(threat * back),
        peak(danger * back * visible),
    ]
    yield "duel", core
    for tag, z in [("assist", support), ("before", old), ("wrong", wrong)]:
        yield tag, np.c_[core, peak(z), peak(z * threat), peak(z * danger)]
    yield "split", np.c_[core, peak(support), peak(support) * peak(threat), peak(support) * peak(danger)]
    yield "pressure", np.c_[base, peak(danger), peak(back * visible)]


def main():
    b, d, src, n, f, a, count, route = data()
    at, source, r, y, train, test = setup(b, d, src, n, f, a)
    g = read("grid", store)
    np.testing.assert_array_equal(r, g["r"])
    death = g["delay"][np.arange(len(r)), g["j"]] <= 128
    out = {}
    for tag, x in design(g, train["rich"]):
        for k, tr, te in folds(b, source):
            for task, target in [("win", y), ("death", death)]:
                out[k + tag + task] = learn(x, target, r, tr, te[: len(src)], x[: len(src)])
                if task == "win" and tag == "base":
                    np.testing.assert_allclose(
                        out[k + tag + task], read("grow", warp)[k + "expandedrich"][: len(src)], atol=1e-6
                    )
        print(tag, flush=True)
    np.savez(store("focus"), **out)


if __name__ == "__main__":
    main()

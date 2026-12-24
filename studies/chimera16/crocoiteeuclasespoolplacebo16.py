"""Test frozen gaze on 0.5-second windows with no losses and no health change."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasespooltrain16 import estimate, risk, weave
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    q = read("apply", store)
    h = read("data", weave)
    z = read("features", weave)
    train = read("train", store)
    designs = dict(risk(h, z))
    stable = (h["x"][: len(src), 0, :, 0] == h["x"][: len(src), -1, :, 0]).all(1)
    quiet = stable & ~h["cues"][: len(src), :, :, 0].any((1, 2))
    post = (o["lag"] == 32) & o["core"]
    unchanged = (o["x"][:, 2, :, 0] == o["x"][:, -1, :, 0]).all(1)
    calm = unchanged & ~o["cue"][:, :, :, 0].any((1, 2))
    y = h["win"][: len(src)]
    for k, _, te in folds(b, src):
        err = {}
        for tag in ["now", "fixed", "wrong", "moved"]:
            _, p = estimate(train, k, te, designs[tag][: len(src)], "now")
            err[tag] = ((p - y) ** 2)[:, None]
        after = {
            tag: ((q[k + name + "direct"] - o["win"]) ** 2)[:, None]
            for tag, name in [("now", "now"), ("fixed", "old"), ("wrong", "swap"), ("moved", "fixed")]
        }
        tests = [("now", "fixed"), ("now", "wrong"), ("now", "moved")]
        for name, mask in dict(stable=stable, quiet=quiet).items():
            compare(rows, d, n["r"], mask, 32, "grid" + name, k[:-1], err, tests, ["win"])
        for name, mask in dict(stable=unchanged, quiet=calm).items():
            compare(rows, d, o["r"], post & mask, 32, "post" + name, k[:-1], after, tests, ["win"])
        # Contrast within rounds represented by both populations. Sample series jointly.
        for tag, left, right in [("stable", stable, unchanged), ("quiet", quiet, calm)]:

            def average(r, mask, values):
                ids, ix, count = np.unique(r[mask], return_inverse=True, return_counts=True)
                delta = values["now"][mask, 0] - values["fixed"][mask, 0]
                return ids, np.bincount(ix, weights=delta) / count

            grid, v1 = average(n["r"], left, err)
            kills, v2 = average(o["r"], right & post, after)
            ids, m, j = np.intersect1d(grid, kills, return_indices=True)
            diff = dict(post=v2[j, None], grid=v1[m, None])
            compare(rows, d, ids, ids >= 0, 32, tag, k[:-1], diff, [("post", "grid")], ["delta"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespoolplacebo.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

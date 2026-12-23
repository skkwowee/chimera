"""Decode the directed event distribution into the same eight
preplant paths as Glance. Compare losses on identical rounds."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, first, score, units
from crocoiteforkscore16 import decode
from crocoiteglanceboard16 import FILE as PRIOR
from crocoitepinchedges16 import edges
from crocoitepinchnet16 import FILE, development, sample


def project(v, feed):
    p, w = edges()
    joint = v[:, 52:].reshape(-1, 50, 6)
    mass = joint.sum(2)
    ally = w[None, :] // 5 == feed[:, None] // 5
    paths = np.zeros((len(v), 8))
    paths[:, 0] = v[:, 0]
    paths[:, 7] = v[:, 1]
    for side, mask in enumerate((ally, ~ally)):
        paths[:, 1 + side] = (joint[:, :, 0] * mask).sum(1)
        paths[:, 3 + 3 * side] = (joint[:, :, 4:].sum(2) * mask).sum(1)
        paths[:, 4 + side] = (joint[:, :, 1:4].sum(2) * mask).sum(1)
    np.testing.assert_allclose(paths.sum(1), 1, atol=1e-5)
    return dict(
        path=paths,
        edge=np.c_[mass, v[:, :2]],
        first=mass @ np.eye(10)[w],
        killer=mass @ np.eye(10)[p],
        fast=v[:, 2:52].sum(1),
        trade=joint[:, :, 1].sum(1),
        repeat=joint[:, :, 4].sum(1),
        traded=joint[:, :, 1] @ np.eye(10)[p],
        respond=(mass * (w == feed[:, None])).sum(1),
    )


def truth(f):
    edge = f["firstedge"]
    branch = f["branch"]
    v = np.zeros((len(edge), 352))
    j = np.arange(len(edge))
    ok = edge < 50
    v[j[~ok], edge[~ok] - 50] = 1
    v[j[ok], 2 + edge[ok]] = f["lag"][ok] <= 32
    v[j[ok], 52 + edge[ok] * 6 + branch[ok]] = 1
    y = project(v, f["feed"])
    np.testing.assert_array_equal(y["path"].argmax(1), f["path"])
    return y


def plan(z, f):
    s = f["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    tick = z["t"][s]
    init = np.zeros(len(s), bool)
    init[first(r, tick, s >= 0, s * 0)] = True
    view = z["view"][s, 3]
    overlap = (view.sum(1) >= 2).any(1)
    return units(
        dict(r=ids), r, dict(all=s >= 0, first=init, overlap=overlap, single=~overlap, no_line=~view.any((1, 2)))
    )


def errors(y, p):
    return np.column_stack([((p[k] - v) ** 2).reshape(len(v), -1).sum(1) for k, v in y.items()])


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as b:
        np.testing.assert_array_equal(f["s"], b["s"])
        y = truth(f)
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            pred = {k: project(f[split + "_" + k].astype(float), f["feed"]) for k in ("pair", "support", "full")}
            score(rows, d, groups, split, "pair", {k: errors(y, v) for k, v in pred.items()}, list(y), "support")
            old = decode(b[split + "_both"].astype(float))
            paths = {k: v["path"] for k, v in pred.items()}
            paths.update(old=old, mean=(old + paths["support"]) / 2)
            score(
                rows,
                d,
                groups,
                split,
                "paths",
                {k: ((v - y["path"]) ** 2).sum(1, keepdims=True) for k, v in paths.items()},
                ["path"],
                "old",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

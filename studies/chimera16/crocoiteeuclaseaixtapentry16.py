"""Predict whether the approaching CT starts a defuse within one or two seconds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapsmoke16 import OUT, compare, controls, data, folds, grid, store


def main(extra=None):
    b, d, src, n, _ = data()
    with np.load(store("tap")) as a, np.load(store("ray")) as ray:
        take = ~a["actual"]
        o = {k: a[k][take] for k in ["r", "tick", "x", "age", "j", "kit", "active", "valid", "bomb"]}
        z = {k: ray[k][take] for k in ray.files if k.endswith("0") or k.endswith("-16")}
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    r = o["r"]
    j = np.arange(len(r))
    u = o["j"]
    assert not o["active"][:, 32].any()
    assert len(np.unique(np.c_[r, u], axis=0)) == len(r)
    y = np.stack([o["active"][:, 33 : 33 + t].any(1) for t in (64, 128)], 1)
    xs, mixed = controls(o, z)
    print("rounds, approaches, starts, mixed rounds", len(np.unique(r)), len(r), y.sum(0), len(np.unique(r[mixed])))
    p = o["x"][j, :33, u]
    gap = o["bomb"][:, None, :] - p[:, :, 2:5]
    distance = np.linalg.norm(gap, axis=2)
    assert (distance[:, -1] <= 100).all()

    def motion(t):
        yaw, pitch = np.deg2rad(p[:, t, 5:7]).T
        look = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        vec = gap[:, t].copy()
        vec[:, 2] -= 64 - 18 * p[:, t, 7]
        aim = (look * vec).sum(1) / np.linalg.norm(vec, axis=1).clip(1)
        return np.c_[
            aim,
            (distance[:, t - 8] - distance[:, t]) / 32,
            np.linalg.norm(gap[:, t] - gap[:, t - 8], axis=1) / 32,
            p[:, t, 7],
        ]

    base = np.c_[xs["base"], distance[:, -1] / 100]
    models = dict(state=xs["base"], distance=base, move=np.c_[base, motion(32)], prior=np.c_[base, motion(16)])
    current = motion(32)
    models.update(
        aim=np.c_[base, current[:, 0]],
        body=np.c_[base, current[:, 1:]],
        pitch=np.c_[base, p[:, 32, 6] / 90],
        raw=np.c_[base, current[:, 1:], p[:, 32, 6] / 90],
    )
    for name in ("current", "flash", "global", "stale"):
        models[name] = np.c_[models["move"], xs[name][:, 9:]]
    if extra is not None:
        return extra(b, d, np.array([lookup[x] for x in code[r]]), o, models)
    pairs = [
        ("distance", "state"),
        ("move", "distance"),
        ("move", "prior"),
        ("current", "move"),
        ("current", "flash"),
        ("current", "global"),
        ("current", "stale"),
    ]
    pairs.extend(
        [
            ("aim", "distance"),
            ("body", "distance"),
            ("move", "body"),
            ("move", "aim"),
            ("aim", "pitch"),
            ("move", "raw"),
        ]
    )
    rows = []
    for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
        assert not tr[te, j].any()
        for rid in np.unique(r):
            assert np.unique(te[r == rid]).size == 1
        weights = tr / np.bincount(r)[r]
        losses = {}
        for name, x in models.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            pred = np.stack([grid(x, target * 0.998 + 0.001, weights, pen)[te, j] for target in y.T], 1)
            losses[name] = (pred - y) ** 2
        compare(rows, d, r, r >= 0, 0, "entry", k[:-1], losses, pairs, ["start64", "start128"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapentry.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

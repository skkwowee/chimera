"""Predict new static-map sightlines from other opponents after a teammate is wounded."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixcross16 import OUT, compare, fit, folds, main, prepare, store
from crocoiteeuclaseaixshelter16 import Path, TriangleMesh, clear, rounds, rtcore_scene


def lines(d, r, x):
    answer = np.zeros(x.shape[:2], bool)
    for name, h in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k in range(x.shape[1]):
            f = x[h, k]
            eye = f[:, :, 2:5].copy()
            eye[:, :, 2] += 64 - 18 * f[:, :, 7]
            body = eye[:, 1].copy()
            body[:, 2] -= 19 - 4 * f[:, 1, 7]
            answer[h, k] = clear(scene, eye[:, 0], eye[:, 1]) | clear(scene, eye[:, 0], body)
        del mesh, scene, tri
    return answer


def audit(b, d, src, n, a, i, j, live, motion, pooled, detail=None):
    r, t, g, valid, targets, baseline, earliest, index = prepare(b, d, src, n, a, i, j, live, motion, pooled)
    with np.load(store("ray")) as ray:
        blocked = ~ray["wall0"][i].transpose(0, 2, 1)[np.arange(len(i)), j]
    h, v = np.where(valid & blocked & (np.arange(10) != g[:, None]))
    slots = np.c_[v, j[h]]
    ticks = np.arange(0, 65, 8)
    future = np.zeros((len(h), len(ticks), 2, 8), "f")
    for rid, start, _, frames, _ in rounds(d):
        subset = np.flatnonzero(r[h] == rid)
        offset = t[h[subset], None] - start + ticks
        row, col = np.where(offset < len(frames))
        k = subset[row]
        future[k, col] = frames[offset[row, col, None], slots[k]]
    pose = a["pose"]
    now = pose[i[h, None], -1, slots]
    np.testing.assert_allclose(now, future[:, 0], atol=1e-4)
    velocity = now[:, :, 2:5] - pose[i[h, None], -2, slots, 2:5]
    horizons = np.array([1, 2, 4])
    # Compare forward and reverse paths, then freeze either participant.
    scale = np.array([[1, 1], [-1, -1], [0, 1], [1, 0]])[:, None, :] * horizons[None, :, None]
    proj = np.repeat(now[:, None], 12, 1)
    proj[:, :, :, 2:5] += velocity[:, None] * scale.reshape(1, 12, 2, 1)
    alive = (future[:, :, :, 0] > 0).all(2)
    future[~alive] = np.repeat(now[:, None], len(ticks), 1)[~alive]
    seen = lines(d, r[h], np.concatenate([future, proj], 1))
    assert not seen[:, 0].any()

    def pool(x):
        result = np.zeros((len(i), x.shape[1]))
        np.maximum.at(result, h, x)
        return result

    labels = pool(seen[:, :9] & alive)
    features = seen[:, 9:].reshape(len(h), 4, 3)
    near = np.exp(-np.linalg.norm(now[:, 0, 2:5] - now[:, 1, 2:5], axis=1) / 800)
    speed = np.linalg.norm(velocity, axis=2) / 32
    core = np.c_[baseline["adjusted"], pool(np.c_[near, speed]), np.bincount(h, minlength=len(i))]
    models = dict(base=core)
    for idx, tag in enumerate(("forward", "reverse", "helper", "enemy")):
        flag = features[:, idx]
        models[tag] = np.c_[core, pool(np.c_[flag, near * flag.any(1)])]
    models["single"] = np.c_[core, pool(features[:, 0].any(1)[:, None])]
    models["backward"] = np.c_[core, pool(features[:, 1].any(1)[:, None])]
    outcomes = dict(
        early=labels[:, :5].any(1),
        open=labels.any(1),
        other=targets["other"],
        death=targets["death"],
        trade=targets["trade"],
    )
    eligible = np.bincount(h, minlength=len(i)) > 0
    print(
        "pairs, eligible, open, open and other hit",
        len(h),
        eligible.sum(),
        outcomes["open"].sum(),
        sum(outcomes["open"] & targets["other"]),
    )
    if detail is not None:
        return detail(
            b, d, index, a, i, j, r, t, h, v, seen[:, :9] & alive, features, core, near, speed, targets, earliest
        )
    rows = []
    for key, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, np.arange(len(i))].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        vals = {}
        for tag, x in models.items():
            vals[tag] = np.stack([(fit(x, y, w, te) - y) ** 2 for y in outcomes.values()], 1)
        for scope, take in dict(all=i >= 0, first=t == earliest[r], eligible=eligible).items():
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                key[:-1],
                vals,
                [("forward", tag) for tag in models if tag not in ("forward", "backward")]
                + [("single", "base"), ("single", "backward")],
                list(outcomes),
            )
        print(key, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixopening.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)

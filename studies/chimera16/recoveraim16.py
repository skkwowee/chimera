"""Project where the next player will take possession of the C4.

The supervised spatial target is a player's XY at a logged pickup.
The object itself is not tracked. Fit only on recoveries in the training
series, predict a marker for all events. For downstream recapture models
cross-fit training coordinates in inner series folds. In evaluation,
report position error conditional on recovery, then predict pickup
incidence and identity across all eligible carrier deaths. Development.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from recoverrace16 import binary, design, joint, labels, rank
from sight16 import TriangleMesh, rtcore_scene
from sklearn.linear_model import Ridge


def basis(d, r):
    with np.load(OUT / "recovergrid-local.npz") as z:
        x, who = z["x"], z["who"]
    i = np.arange(len(r))
    p = x[i, -2, who]
    motion = p[:, :2] - x[i, 1, who, :2]
    ally = np.linalg.norm(p[:, None, :3] - x[:, -1, :5, :3], axis=-1)
    peer = np.where(x[:, -1, :5, 5] > 0, ally, np.inf).argmin(1)

    def unit(yaw):
        angle = np.deg2rad(yaw)
        return np.c_[np.cos(angle), np.sin(angle)]

    aim = unit(p[:, 3])
    old = unit(x[i, 0, who, 3])
    other = unit(x[i, -1, peer, 3])
    # Approximate horizontal room for the object. No attempted trajectory simulation.
    gap = np.zeros(len(r))
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = p[ix, :3].copy()
        origin[:, 2] += 42 - 12 * p[ix, 11]
        direction = np.c_[aim[ix], np.zeros(len(ix), dtype="f")]
        gap[ix] = scene.run(origin, direction, query="DISTANCE").clip(0, 200)
        del mesh, scene, tri
    assert np.isfinite(gap).all()
    speed = motion / 100
    speed = speed / np.linalg.norm(speed, axis=1, keepdims=True).clip(min=1)
    room = gap[:, None] / 200
    pitch = np.sin(np.deg2rad(p[:, 4:5]))

    def block(*a):
        return np.stack(a, axis=2)

    return p[:, :3], dict(
        origin=block(aim * 0),
        old=block(old),
        peer=block(other),
        velocity=block(speed),
        facing=block(aim),
        motion=block(aim, speed),
        wall=block(aim, speed, aim * room, aim * pitch, aim * p[:, 11:12]),
    )


def project(x, delta, a, b):
    # Shared scalar coefficients in both spatial directions preserve rotation symmetry.
    coef = Ridge(alpha=1, fit_intercept=False).fit(x[a].reshape(-1, x.shape[2]), delta[a].ravel()).coef_
    return x[b] @ coef


def features(xyz, offset, pos, live, state):
    marker = xyz.copy()
    marker[:, :2] += offset
    line = np.linalg.norm(pos - marker[:, None], axis=2)
    near = np.exp(-line / 650) * live
    tight = np.exp(-line / 180) * live
    t, b = near[:, :5], near[:, 5:]
    team = np.c_[state, t.max(1), t.sum(1), b.max(1), b.sum(1), tight[:, :5].max(1), tight[:, 5:].max(1)]
    ids = np.stack([np.log1p(line), np.exp(-line / 220), np.exp(-line / 900)], 2) * live[:, :, None]
    return team, ids[:, :5]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, live, team, ind = design()
    wait, who = labels()
    xyz, forms = basis(d, r)
    with np.load(OUT / "recovergrid-local.npz") as z:
        delta = z["pickup_xyz"][:, :2] - xyz[:, :2]
        pos = z["x"][:, -1, :, :3]
    ok = wait > 0
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        ix = r[use]
        estimate = {k: np.full_like(delta, np.nan) for k in forms}
        probs = {(k, h): np.full((len(r), 6), np.nan) for k in ("origin", "old", "facing", "wall") for h in (2, 5)}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert np.isnan(estimate["origin"][b]).all()
            g = pd.factorize(d.series.iloc[r], sort=True)[0] % 3
            for k, x in forms.items():
                estimate[k][b] = project(x, delta, a & ok, b)
                if (k, 5) not in probs:
                    continue
                offset = np.zeros_like(xyz[:, :2])
                for f in range(3):
                    if (a & (g == f)).any():
                        offset[a & (g == f)] = project(x, delta, a & (g != f) & ok, a & (g == f))
                offset[b] = estimate[k][b]
                u, v = features(xyz, offset, pos, live, team["status"])
                if k == "origin":
                    np.testing.assert_allclose(u, team["line"], atol=1e-5)
                    np.testing.assert_allclose(v, ind["line"], atol=1e-5)
                for h in (2, 5):
                    y = ok & (wait <= 64 * h)
                    p = binary(u, y, a, b)
                    s = rank(v, who, live[:, :5], a & y, b)
                    probs[k, h][b] = joint(p, s)
        assert all(np.array_equal(np.isfinite(v).all(1), use) for v in [*estimate.values(), *probs.values()])
        saved = {k: v[use] for k, v in estimate.items()}
        for group, sel in [("all", ok), ("quick", ok & (wait <= 128)), ("later", wait > 128)]:
            z = sel & use
            diff = setup(d, r[z])
            err = {k: np.linalg.norm(v[z] - delta[z], axis=1).astype(float) for k, v in estimate.items()}
            for k, v in err.items():
                row = dict(
                    split=split,
                    task="position",
                    scope=group,
                    model=k,
                    n=z.sum(),
                    error=v.mean(),
                    median=np.median(v),
                    within100=(v <= 100).mean(),
                    shift=np.linalg.norm(estimate[k][z], axis=1).mean(),
                )
                for ref in ("origin", "facing", "old", "motion"):
                    row.update({ref + "_" + u: w for u, w in diff(err[ref] - v).items()})
                rows.append(row)
        diff = setup(d, ix)
        for h in (2, 5):
            v = {k: p[use] for (k, s), p in probs.items() if s == h}
            saved.update({k + str(h): p for k, p in v.items()})
            with np.load(OUT / f"recoverrace-{split}-local.npz") as ref:
                np.testing.assert_allclose(v["origin"][:, 0], 1 - ref[f"p{h}_line"], atol=1e-5)
            y = np.where(ok[use] & (wait[use] <= h * 64), 1 + who[use], 0)
            for task in ("pickup", "joint"):
                loss = {
                    k: (p[:, 0] - (y == 0)) ** 2 if task == "pickup" else ((p - np.eye(6)[y]) ** 2).sum(1)
                    for k, p in v.items()
                }
                for k, err in loss.items():
                    row = dict(split=split, task=task, scope=f"{h}s", model=k, n=len(y), brier=err.mean())
                    for ref in ("origin", "facing", "old"):
                        row.update({ref + "_" + u: w for u, w in diff(loss[ref] - err).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"recoveraim-{split}-local.npz", r=ix, tick=tick[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recoveraim.csv", index=False)
    print(
        out.query("scope=='all' and model in ('origin','facing','wall')").iloc[:, :13].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()

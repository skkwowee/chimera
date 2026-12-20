"""At known injuries, test pre-hit static and extrapolated helper sightlines.
Uses earlier half-second crouch estimates and pre-hit 8 Hz movement.
All opponent geometry is spectator-only. No observed post-hit features.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import OUT, development, folds, load_forecasts
from impacthelper16 import candidates
from impactoccur16 import fit
from impactvalue16 import state
from order16 import interval, weights
from sight16 import clear


def geometry(d, h, r, j, idx, k, incoming=False):
    row = r[idx]
    age, i = np.load(OUT / "retaliate-local.npz")["event"][row, j[idx], :2].T
    if incoming:
        k, i = i, k
    t = 15 - age // 8
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")

    def points(slot, height, duck):
        x = pose[row, t, slot]
        last = pose[row, t - 1, slot]
        start = x[:, :3].copy()
        start[:, 2] += height - duck * h[row, 15 - age // 32, slot, 11]
        move = x[:, :3] - last[:, :3]
        move[:, 2] = 0
        move *= np.minimum(1, 31.25 / np.linalg.norm(move, axis=1).clip(min=1))[:, None]
        return start, move

    eye, step = points(k, 64, 18)
    torso, drift = points(i, 45, 14)
    yaw, pitch = np.deg2rad(pose[row, t, k, 3:5]).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    out = np.zeros((len(row), 5, 3))
    for name, ix in d.iloc[row].groupby("map").indices.items():
        mesh = Angles(name, None)

        def project(start, v, s, ix=ix, scene=mesh.scene):
            a = start[ix]
            b = a + s * v[ix]
            if s:
                ok = clear(scene, a, b)
                b[~ok] = a[~ok]
            return b

        for col, s in enumerate([0, 1, 2, -1, -2]):
            a = project(eye, step, s)
            b = project(torso, drift, s)
            ray = clear(mesh.scene, a, b)
            delta = b - a
            dot = (delta * aim[ix]).sum(1) / np.linalg.norm(delta, axis=1).clip(min=1)
            close = np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 10)
            out[ix, col] = np.c_[ray, close, ray * close]
    return out


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, x, y, lag, prior = candidates(d, h)
    z = geometry(d, h, r, j, idx, k)
    np.save(OUT / "allyangle-local.npy", z)
    full = x["full"]
    now = np.c_[full, z[:, 0]]
    blocks = dict(
        base=full,
        now=now,
        aim=np.c_[full, z[:, 0, 1]],
        ray=np.c_[full, z[:, 0, 0]],
        forward=np.c_[now, z[:, 1:3].reshape(len(idx), -1)],
        reverse=np.c_[now, z[:, 3:].reshape(len(idx), -1)],
    )
    v = state(d, h, r, j)
    winner = d.win.to_numpy()[r] == (j < 5)
    rows = []
    alerts = []
    for task in ("reply", "winner"):
        if task == "winner":

            def pool(f):
                out = np.full((len(r), f.shape[1]), -np.inf)
                np.maximum.at(out, idx, f)
                return np.c_[v, np.where(np.isfinite(out), out, 0)]

            blocks = {key: pool(f) for key, f in blocks.items()}
        e = r[idx] if task == "reply" else r
        label = y if task == "reply" else winner
        use = e < n
        f = d.iloc[e[use]].reset_index(drop=True)
        w = weights(f)
        for split in ("teams", "maps"):
            pred = {key: np.full(len(e), np.nan) for key in blocks}
            for _, _, tr, te in folds(d, split == "maps"):
                a, b = np.isin(e, tr), np.isin(e, te)
                if not b.any():
                    continue
                assert not set(d.series.iloc[e[a]]) & set(d.series.iloc[e[b]])
                for key, m in blocks.items():
                    pred[key][b] = fit(m, label, a, b)
            assert all(np.array_equal(np.isfinite(p), use) for p in pred.values())
            if task == "reply":
                np.testing.assert_allclose(
                    pred["base"][use], np.load(OUT / f"impacthelper-{split}-local.npz")["full"], atol=1e-6
                )
                for key, scores in pred.items():
                    top = pd.Series(scores[use]).groupby(idx[use]).idxmax().to_numpy()
                    for level in (0, 0.2, 0.5):
                        pick = top[scores[use][top] >= level]
                        if not len(pick):
                            continue
                        good = pick[y[use][pick]]
                        alerts.append(
                            dict(
                                split=split,
                                model=key,
                                level=level,
                                calls=len(pick),
                                coverage=len(pick) / len(top),
                                hits=len(good),
                                false_calls=len(pick) - len(good),
                                rate=len(good) / len(pick),
                                forecast=scores[use][pick].mean(),
                                lead=np.median(lag[use][good]) / 64 if len(good) else np.nan,
                            )
                        )
            for key, ctrl in [
                ("aim", "base"),
                ("ray", "base"),
                ("now", "aim"),
                ("now", "base"),
                ("forward", "now"),
                ("reverse", "now"),
                ("forward", "reverse"),
                ("forward", "base"),
            ]:
                loss = (pred[key][use] - label[use]) ** 2
                diff = (pred[ctrl][use] - label[use]) ** 2 - loss
                rows.append(
                    dict(
                        task=task,
                        split=split,
                        model=key,
                        control=ctrl,
                        n=len(f),
                        brier=w @ loss,
                        **interval(f, w, diff),
                    )
                )
    pd.DataFrame(alerts).to_csv(OUT / "allyanglecalls.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allyangle.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

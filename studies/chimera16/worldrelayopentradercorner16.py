"""Recast projected wall clearance in both directions for every live pair."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteonairray16 import TriangleMesh, clear, eye, rtcore_scene
from worldrelayopentraderveil16 import OUT, choice, visibility


def project(d, x, u, v, blocked, *, past=16):
    with np.load(OUT / "exactgrid-local.npz") as f:
        rows = np.searchsorted(f["r"], d.kill_row)
        h = np.flatnonzero(f["offsets"] == past).item()
        old = f["x"][rows, h]
        valid = f["present"][rows, h] & (old[:, :, 5] > 0)
    delta = x[:, :, :3] - old[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 64 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    delta[~valid] = 0
    out = np.zeros((*u.shape, 2, 3), bool)
    for name, ids in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row = ids[:, None]
        src = x[row, u[ids]].reshape(-1, 15)
        dst = x[row, v[ids]].reshape(-1, 15)
        left = delta[row, u[ids]].reshape(-1, 3)
        right = delta[row, v[ids]].reshape(-1, 3)
        for j, sign in enumerate([1, -1]):
            for h, scale in enumerate([0, 0.5, 1, 2]):
                a, b = src.copy(), dst.copy()
                a[:, :3] += sign * scale * left
                b[:, :3] += sign * scale * right
                body = b[:, :3].copy()
                body[:, 2] += 45 - 14 * b[:, 11]
                sight = clear(scene, eye(a), eye(b)) | clear(scene, eye(a), body)
                if not h:
                    np.testing.assert_array_equal(sight, ~blocked[ids].ravel())
                    continue
                ok = clear(scene, eye(src), eye(a)) & clear(scene, eye(dst), eye(b))
                out[ids, :, j, h - 1] = (sight & ok).reshape(len(ids), 40)
        del mesh, scene, tri
    return out


def main():
    d, edge, first, lag, aim, unique, truth, x, _, _, u, v, _, _, flash, veil, blocked, prior, groups = visibility()
    rays = project(d, x, u, v, blocked)
    fwd, rev = rays[:, :, 0], rays[:, :, 1]
    eligible = groups["unseen"] & (aim >= np.exp(-0.5))
    for key, m in dict(
        toward=fwd.any(2) & ~rev.any(2),
        away=rev.any(2) & ~fwd.any(2),
        both=fwd.any(2) & rev.any(2),
        neither=~rays.any((2, 3)),
    ).items():
        print(key, (eligible & m).sum(), (eligible & m & first).sum())

    def add(m):
        return np.dstack([m, m * aim[:, :, None]])

    candidates = dict(
        base=aim[:, :, None],
        forward=add(fwd),
        reverse=add(rev),
        either=add(fwd | rev),
        joint=np.dstack([add(fwd), add(rev)]),
    )
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        z = edge["aligned"]
        flags = np.stack([flash, veil, blocked, prior], axis=2)
        z = np.dstack([z, flags, np.roll(flags, 20, axis=1)])

        z = np.dstack([z, aim, np.roll(aim, 20, axis=1)])
        for key, angle in candidates.items():
            p = choice(z if key == "base" else np.dstack([z, angle, np.roll(angle, 20, axis=1)]), first, masks)
            np.testing.assert_allclose(p.sum(1), 1)
            loss = -np.log(p[truth])
            if key == "forward":
                forward_loss = loss
            if key == "either":
                diff = np.bincount(s, forward_loss - loss)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                print(name, "direction interval", np.quantile(diff, [0.025, 0.975]))
            if key == "base":
                ref = loss
            boot = np.bincount(s, loss - ref)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            occ = -np.log(np.where(unique, 1 - p[:, -1], p[:, -1]))
            rows.append(
                dict(
                    split=name,
                    model=key,
                    logloss=loss.mean(),
                    delta=(loss - ref).mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    occurrence=occ.mean(),
                    identity=(loss - occ).sum() / unique.sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradercorner16_scores.csv", index=False)


if __name__ == "__main__":
    main()

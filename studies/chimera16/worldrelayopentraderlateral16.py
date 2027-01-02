"""Probe lateral eye clearance and test directional movement at fixed geometry."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteonairray16 import TriangleMesh, clear, eye, rtcore_scene
from worldrelayopentraderveil16 import OUT, choice, visibility


def project(d, x, u, v, blocked):
    with np.load(OUT / "exactgrid-local.npz") as f:
        rows = np.searchsorted(f["r"], d.kill_row)
        h = np.flatnonzero(f["offsets"] == 16).item()
        old = f["x"][rows, h]
        valid = f["present"][rows, h] & (old[:, :, 5] > 0)
    delta = x[:, :, :3] - old[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 64 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    delta[~valid] = 0

    ok = np.zeros((*u.shape, 2, 3), bool)
    opened = np.zeros_like(ok)
    velocity = np.zeros(u.shape)
    for name, ids in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row = ids[:, None]
        src = x[row, u[ids]].reshape(-1, 15)
        dst = x[row, v[ids]].reshape(-1, 15)
        left = delta[row, u[ids]].reshape(-1, 3)

        axis = dst[:, :3] - src[:, :3]
        lateral = np.stack([-axis[:, 1], axis[:, 0], np.zeros(len(axis))], axis=1)
        lateral /= np.linalg.norm(lateral, axis=1, keepdims=True).clip(1)
        velocity[ids] = ((left * lateral).sum(1) / 64).reshape(len(ids), 40)
        body = dst[:, :3].copy()
        body[:, 2] += 45 - 14 * dst[:, 11]
        origin = eye(src)
        for j, sign in enumerate([1, -1]):
            for h, scale in enumerate([8, 16, 32]):
                point = origin + sign * scale * lateral
                free = clear(scene, origin, point)
                sight = clear(scene, point, eye(dst)) | clear(scene, point, body)
                ok[ids, :, j, h] = free.reshape(len(ids), 40)
                opened[ids, :, j, h] = (free & sight & blocked[ids].ravel()).reshape(len(ids), 40)
        del mesh, scene, tri
    return ok, opened, velocity


def main():
    d, edge, first, lag, aim, unique, truth, x, _, _, u, v, _, _, flash, veil, blocked, prior, groups = visibility()
    ok, opened, speed = project(d, x, u, v, blocked)
    asym = opened[:, :, 0].astype(float) - opened[:, :, 1]
    signed = asym * speed[:, :, None]
    print("openings, hits, moving toward, hits toward")
    for h in range(3):
        mask = (asym[:, :, h] != 0) & groups["unseen"]
        toward = signed[:, :, h] > 0
        print(mask.sum(), (mask & first).sum(), (mask & toward).sum(), (mask & toward & first).sum())
    baseline = np.dstack([ok.mean(2), abs(speed)])
    probe = opened.any(2)
    fixed = np.dstack([baseline, probe, probe * aim[:, :, None]])

    def motion(value):
        return np.dstack([fixed, value, value * aim[:, :, None]])

    rnd = np.random.default_rng(16).choice([-1, 1], size=(len(d), 10))
    candidates = dict(
        fixed=fixed,
        feasible=baseline,
        direction=motion(signed),
        shuffled=motion(signed * rnd[np.arange(len(d))[:, None], u, None]),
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
            p = choice(np.dstack([z, angle, np.roll(angle, 20, axis=1)]), first, masks)
            np.testing.assert_allclose(p.sum(1), 1)
            loss = -np.log(p[truth])

            if key == "direction":
                actual = loss
            if key == "shuffled":
                ci = np.bincount(s, actual - loss)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                print(name, "signed vs shuffled", np.quantile(ci, [0.025, 0.975]))
            if key == "fixed":
                ref = loss
            top = np.argsort(-p[:, :40].max(1))[:100]
            hits = top[first[top, p[:, :40].argmax(1)[top]]]
            boot = np.bincount(s, loss - ref)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            occ = -np.log(np.where(unique, 1 - p[:, -1], p[:, -1]))
            rows.append(
                dict(
                    split=name,
                    model=key,
                    correct=len(hits),
                    forecast=p[top, :40].max(1).mean(),
                    median_ms=np.median(lag[hits]) * 1000 / 64,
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
    table.to_csv(OUT / "worldrelayopentraderlateral16_scores.csv", index=False)


if __name__ == "__main__":
    main()

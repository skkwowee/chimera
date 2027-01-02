"""Endpoint-specific obstruction, smoke and angular alignment in opening fights."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene
from worldrelaypeekopeningreach16 import OUT, logistic, prepare, rays


def body(d, x, a, b, clock, *, depth_only=False):
    i = np.arange(len(d))[:, None]
    eye = x[i, a, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[i, a, 11]
    center = x[i, b, :3].copy()
    duck = x[i, b, 11]
    center[:, :, 2] += 45 - 14 * duck
    head = center.copy()
    head[:, :, 2] = x[i, b, 2] + 64 - 18 * duck
    low = center.copy()
    low[:, :, 2] = x[i, b, 2] + 19 - 6 * duck
    diff = center - eye
    side = np.stack([-diff[:, :, 1], diff[:, :, 0], np.zeros_like(duck)], 2)
    side *= 10 / np.linalg.norm(side, axis=2, keepdims=True).clip(min=1)
    ends = np.stack([center, head, center + side, center - side, low, low + side * 0.6, low - side * 0.6], 2)
    start = np.broadcast_to(eye[:, :, None, :], ends.shape)
    wall = np.zeros(ends.shape[:-1], bool)
    for name, g in [] if depth_only else d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        wall[g] = clear(scene, start[g].reshape(-1, 3), ends[g].reshape(-1, 3)).reshape(wall[g].shape)
        del mesh, scene, tri
    smoke = np.zeros_like(wall)
    depth = np.zeros_like(wall, dtype=float)
    scale = np.array([144, 144, 100])
    delta = ends - start
    for (series, demo), g in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            begin, finish, bounds = f["start"], f["end"], f["rounds"]
        for row in g:
            lo, hi = bounds[d["round"].iloc[row] - 1]
            tick = lo + clock[row] * 64
            events = sorted(
                [
                    (t, k, key, (u, v, w))
                    for k, bank in [("start", begin), ("end", finish)]
                    for t, key, u, v, w in bank
                    if lo <= t <= tick <= hi
                ]
            )
            active = {}
            for t, k, key, xyz in events:
                if k == "start":
                    active[key] = (t, xyz)
                else:
                    active.pop(key, None)
            for t, xyz in active.values():
                if tick - t >= 23 * 64:
                    continue
                ray = delta[row] / scale
                offset = (np.asarray(xyz) + [0, 0, 60] - start[row]) / scale
                if depth_only:
                    norm = (ray**2).sum(-1).clip(min=1e-12)
                    along = (offset * ray).sum(-1) / norm
                    gap = 1 - ((offset - along[..., None] * ray) ** 2).sum(-1)
                    half = np.sqrt(gap.clip(min=0) / norm)
                    length = ((along + half).clip(0, 1) - (along - half).clip(0, 1)) * np.linalg.norm(
                        delta[row], axis=-1
                    )
                    depth[row] = np.maximum(depth[row], length)
                    continue
                frac = ((offset * ray).sum(-1) / (ray**2).sum(-1).clip(min=1e-12)).clip(0, 1)
                smoke[row] |= ((offset - frac[..., None] * ray) ** 2).sum(-1) <= 1
    if depth_only:
        return depth
    yaw, pitch = np.deg2rad(x[i, a, 3:5]).transpose(2, 0, 1)
    look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    dot = (look[:, :, None] * delta).sum(-1) / np.linalg.norm(delta, axis=3).clip(min=1)
    err = np.rad2deg(np.arccos(dot.clip(-1, 1)))
    return wall, smoke, err, wall & ~smoke & (x[i, a, 14, None] < 0.1)


def main():
    stem = "worldrelaypeekopeningbody16"
    d, s, teams, pair, x, _, r, a, b, idx, stamp, late, quiet, sight, aim, basic, view, _, _ = prepare()
    eligible = quiet & ~sight
    hits = eligible & late
    assert hits.sum() == 71
    with np.load(OUT / "exactgrid-local.npz") as f:
        pos = pd.Index(f["r"]).get_indexer(d.key)
        assert (pos >= 0).all()
        np.testing.assert_array_equal(f["tick"][pos], d.tick)
        offsets = f["offsets"][6:10]
        np.testing.assert_array_equal(offsets, [0, 8, 16, 32])
        poses = f["x"][pos, 6:10]
        np.testing.assert_allclose(poses[:, 0], x)
        valid = f["remaining"][pos, None] >= offsets
        assert f["present"][pos, 6:10][valid].all()
    frame = d.iloc[np.repeat(r, 4)].reset_index(drop=True)
    wall, smoke = rays(frame, poses.reshape(-1, 10, 15), frame.age.to_numpy() + np.tile(offsets, len(d)) / 64)

    def pairs(field):
        return np.stack([field.reshape(len(d), 4, 10, 10)[idx, j, a, b] for j in range(4)], 2)

    blocked = ~pairs(wall)
    fog = pairs(smoke)
    flash = poses[idx, :, a, 14] >= 0.1
    alive = valid[:, None, :] & (poses[idx, :, a, 5] > 0) & (poses[idx, :, b, 5] > 0)
    line = alive & ~(blocked | fog | flash)
    np.testing.assert_array_equal(line[:, :, 0], sight)
    assert (line[:, :, 3] & hits).sum() == 30
    u, j = np.where(hits)
    src = a[u, j]
    dst = b[u, j]
    dt = stamp[u, j]
    with np.load(OUT / "refugegrid-local.npz") as f:
        keys = pd.MultiIndex.from_arrays([f[k] for k in ["r", "tick", "i", "j"]])
        match = keys.get_indexer(pd.MultiIndex.from_arrays([d.key.to_numpy()[u], d.tick.to_numpy()[u] + dt, src, dst]))
        found = match >= 0
        off = f["off"]
        ids = np.flatnonzero(np.isin(off, [-16, -8, -1]))
        np.testing.assert_array_equal(off[ids], [-16, -8, -1])
        pre = f["x"][match[found]][:, ids].reshape(-1, 10, 15)
    frame = d.iloc[np.repeat(u[found], 3)].reset_index(drop=True)
    t = dt[found, None] + off[ids]
    w, m = rays(frame, pre, frame.age.to_numpy() + t.ravel() / 64)
    h = np.repeat(src[found], 3)
    v = np.repeat(dst[found], 3)
    z = np.arange(len(pre))
    assert (pre[z, h, 5] > 0).all() and (pre[z, v, 5] > 0).all()
    prior = (w[z, h, v] & ~m[z, h, v] & (pre[z, h, 14] < 0.1)).reshape(-1, 3)
    unresolved = ~line[u[found], j[found]].any(1) & ~prior.any(1)
    assert unresolved.sum() == 20
    pw, pm, err, visible = body(frame, pre, h[:, None], v[:, None], frame.age.to_numpy() + t.ravel() / 64)
    np.testing.assert_array_equal(pw[:, 0, :2].any(1), w[z, h, v])
    np.testing.assert_array_equal(pm[:, 0, 0], m[z, h, v])
    counts = []
    for group, mask in [("all", found[found]), ("unresolved", unresolved), ("resolved", ~unresolved)]:
        for k, lag in enumerate([-16, -8, -1]):
            sel = 3 * np.where(mask)[0] + k
            seen = visible[sel, 0]
            error = err[sel, 0]
            counts.append(
                dict(
                    group=group,
                    tick=lag,
                    n=len(sel),
                    wall_clear=pw[sel, 0].any(1).sum(),
                    smoke_clear=(pw[sel, 0] & ~pm[sel, 0]).any(1).sum(),
                    visible=seen.any(1).sum(),
                    aligned=(error <= 5).any(1).sum(),
                    visible_aligned=(seen & (error <= 5)).any(1).sum(),
                    ever=visible.reshape(-1, 3, 7)[mask].any((1, 2)).sum(),
                )
            )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    w0, m0, ang, vis = body(d, x, a, b, d.age.to_numpy())
    np.testing.assert_array_equal(w0[:, :, :2].any(2), ~blocked[:, :, 0])
    np.testing.assert_array_equal(m0[:, :, 0], fog[:, :, 0])
    base = np.concatenate(
        [
            basic,
            view,
            np.stack([blocked[:, :, 0], fog[:, :, 0], flash[:, :, 0], fog[:, :, 0] * aim, flash[:, :, 0] * aim], 2),
        ],
        2,
    )
    extra = np.stack([vis.any(2), vis.mean(2), (vis * np.exp(-ang / 20)).max(2)], 2)
    models = dict(
        base=base, body=np.concatenate([base, extra], 2), swap=np.concatenate([base, np.roll(extra, 4, axis=1)], 2)
    )
    tasks = [("sampled", eligible & line.any(2)), ("late", hits)]
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "map":
                tr = ~np.isin(s, d.attrs["map_series"][f])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in tasks:
            for model, z in models.items():
                p = logistic(z, target, masks)
                p[~eligible] = 0
                loss = ((p - target) ** 2).mean(1)
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                j = p.argmax(1)
                top = np.argsort(-p[r, j])[:30]
                good = top[target[top, j[top]]]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top, j[top]].mean(),
                        top30=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / target.sum(),
                        median_ms=np.median(stamp[good, j[good]]) * 1000 / 64
                        if len(good) and task == "late"
                        else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()

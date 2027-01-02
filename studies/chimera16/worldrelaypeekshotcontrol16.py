"""Compare aligned fire and nonfire pairs at active development clocks."""

import numpy as np
import pandas as pd
from crocoiteonairray16 import FILE
from scipy.stats import ks_2samp
from worldrelaypeekshotpressure16 import (
    OFF,
    OUT,
    ROOT,
    Path,
    TriangleMesh,
    clear,
    degrees,
    development,
    logistic,
    route_features,
    route_grid,
    rtcore_scene,
)


def prepare(*, injury=False):
    meta = development()[0]
    parts = []
    ix = np.searchsorted(OFF, [-16, -8, -1, 0, 16, 32])
    np.testing.assert_array_equal(OFF[ix], [-16, -8, -1, 0, 16, 32])
    for name in sorted((meta.series.astype(str) + "/" + meta.demo).unique()):
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            parts.append((f["r"], f["i"], f["t"], f["remaining"], f["x"][:, ix]))
    key, i, t, remaining, poses = [np.concatenate(v) for v in zip(*parts)]
    with np.load(FILE) as f:
        for field, col in [("r", key), ("t", t), ("i", i)]:
            np.testing.assert_array_equal(f[field], col)
        view = f["view"][:, np.flatnonzero(f["off"] == -1).item()]
    anchors = np.flatnonzero(np.r_[True, (np.diff(key) != 0) | (np.diff(t) != 0)])
    assert len(anchors) == len(set(zip(key, t)))
    pose = poses[:, 2]
    theta = degrees(pose)
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    theta = np.where(enemy[None, :, :] & (pose[:, None, :, 5] > 0), theta, np.inf)
    ids, a = np.where(
        (pose[:, :, 5] > 0)
        & (pose[:, :, 14] < 0.1)
        & (theta.min(2) <= 5)
        & np.isin(np.arange(len(key)), anchors)[:, None]
    )
    b = theta[ids, a].argmin(1)
    with np.load(OUT / "popfire-local.npz") as f:
        q, tick, src, _, gun, kind, _ = f["events"].T
    fire = (kind == 2) & (gun == 1) & (src >= 0) & (src < 10)

    def code(q, tick, src):
        return (q.astype(np.int64) * 10 + src) * 10000000 + tick

    events = np.unique(code(q[fire], tick[fire], src[fire]))
    when = code(key[ids], t[ids], a)
    fired = np.isin(when, events)
    recent = np.searchsorted(events, when) > np.searchsorted(events, when - 32)
    target_fired = np.isin(code(key[ids], t[ids], b), events)
    keep = view[ids, a, b] & ~recent & ~target_fired & (poses[ids, 0, b, 5] > 0) & (poses[ids, 1, b, 5] > 0)
    ids, a, b, fired = [v[keep] for v in (ids, a, b, fired)]
    d = meta.iloc[key[ids]].reset_index(drop=True)
    r = np.arange(len(ids))
    earlier, old, x, now, mid, end = poses[ids].transpose(1, 0, 2, 3)
    routes = True
    eye = x[r, a, :3].copy()
    eye[:, 2] += 64 - 18 * x[r, a, 11]
    delta = x[r, b, :3] - old[r, b, :3]
    delta[:, 2] = 0
    velocity = delta * (16 / 7)
    velocity *= np.minimum(1, 65 / np.linalg.norm(velocity, axis=1, keepdims=True).clip(min=1))

    def endpoints(pose, move=0):
        point = pose[r, b, :3] + move
        duck = pose[r, b, 11]
        head = point.copy()
        head[:, 2] += 64 - 18 * duck
        body = point.copy()
        body[:, 2] += 45 - 14 * duck
        return [head, body]

    points = np.stack(
        endpoints(x) + endpoints(x, velocity) + endpoints(end) + endpoints(earlier) + endpoints(old) + endpoints(mid), 1
    )
    rays = np.zeros((len(d), 12), bool)
    hidden = np.zeros((len(d), 8, 6), bool)
    feasible = hidden.copy()
    for name, g in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rays[g] = clear(scene, np.repeat(eye[g], 12, axis=0), points[g].reshape(-1, 3)).reshape(-1, 12)
        if routes:
            hidden[g], feasible[g] = route_grid(scene, x[g, b[g], :3], eye[g], points[g, :2])
        del mesh, scene, tri
    assert rays[:, :2].any(1).all()
    projected = ~rays[:, 2:4].any(1)
    valid = remaining[ids] >= 32
    alive = valid & (end[r, b, 5] > 0)
    cover = alive & ~rays[:, 4:6].any(1)
    dead = valid & ~alive
    norm = np.linalg.norm(delta, axis=1)
    heading = delta[:, :2] / norm[:, None].clip(min=1)
    pre = (old[r, b, :2] - earlier[r, b, :2]) * 7 / 8
    brake = (pre * heading).sum(1) - norm
    leaving = ~rays[:, 6:8].any(1) | ~rays[:, 8:10].any(1)
    moving = norm >= 8
    reverse = cover & moving & (((end[r, b, :2] - x[r, b, :2]) * heading).sum(1) <= -12)
    distance = np.linalg.norm(x[r, a, :3] - x[r, b, :3], axis=1)
    checked = route_features(feasible, delta)
    raw = route_features(hidden, delta)
    error = theta[ids, a, b]
    features = np.c_[
        error / 5, np.log1p(distance / 100), norm / 25, brake / 25, checked[:, 0], raw[:, 0], x[r, b, 5] / 100
    ]
    base = np.c_[
        np.ones(len(d)),
        features,
        checked[:, 1:],
        raw[:, 1:],
        projected,
        leaving,
        x[r, a, 8].clip(0, 30) / 30,
        x[r, a, 9:11],
        x[r, b, 6] / 100,
        x[r, b, 14] >= 0.1,
        np.exp(-theta[ids, b, a] / 15),
        a < 5,
        np.linalg.norm(x[r, a, :3] - old[r, a, :3], axis=1) / 25,
    ]
    if injury:
        return (
            d,
            fired,
            moving,
            base,
            cover,
            valid,
            key[ids],
            t[ids],
            a,
            b,
            x,
            now,
            mid,
            end,
            heading,
            norm,
            projected,
            raw,
        )
    return d, fired, moving, leaving, features, key, ids, cover, reverse, dead, valid, base


def main():
    d, fired, moving, leaving, features, key, ids, cover, reverse, dead, valid, base = prepare()
    matches = []
    for g in d.groupby("map").indices.values():
        for h in g[fired[g] & moving[g] & leaving[g]]:
            candidates = g[~fired[g] & moving[g] & leaving[g] & (key[ids[g]] != key[ids[h]])]
            if not len(candidates):
                continue
            cost = np.linalg.norm(features[candidates] - features[h], axis=1)
            if cost.min() < 0.65:
                matches.append((h, candidates[cost.argmin()]))
    yes, no = np.asarray(matches, int).reshape(-1, 2).T
    sel = moving & leaving
    print("matches", len(yes), len(np.unique(no)))
    counts = []
    for label, g in [
        ("fire", np.where(fired)[0]),
        ("silent", np.where(~fired)[0]),
        ("out_fire", np.where(sel & fired)[0]),
        ("out_silent", np.where(sel & ~fired)[0]),
        ("matched_fire", yes),
        ("matched_silent", no),
    ]:
        counts.append(
            dict(
                group=label,
                n=len(g),
                unique=len(np.unique(g)),
                cover=cover[g].sum(),
                reversed=reverse[g].sum(),
                dead=dead[g].sum(),
                short=(~valid[g]).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcontrol16_counts.csv", index=False)
    balance = []
    for j, name in enumerate(["error", "range", "speed", "brake", "checked", "raw", "health"]):
        v = features[:, j]
        balance.append(
            dict(
                feature=name,
                before=ks_2samp(v[sel & fired], v[sel & ~fired]).statistic,
                after=ks_2samp(v[yes], v[no]).statistic,
            )
        )
    table = pd.DataFrame(balance)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcontrol16_balance.csv", index=False)
    designs = dict(base=base, fire=np.c_[base, fired])
    tasks = [("cover", cover), ("death", dead), ("reverse", reverse)]
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in tasks:
            for model, z in designs.items():
                p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
                if task in ("reverse", "held"):
                    p[~moving] = 0
                loss = (p - y) ** 2
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                top = np.argsort(-p)[:100]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        fire_prediction=p[fired].mean(),
                        top100=y[top].sum(),
                        forecast=p[top].mean(),
                        coverage=y[top].sum() / y.sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcontrol16_scores.csv", index=False)


if __name__ == "__main__":
    main()

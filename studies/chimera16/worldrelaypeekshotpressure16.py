"""At a fresh shot, test prior aligned teammate shots and target movement behind geometry."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene
from worldrelaypeekshotaccuracy16 import OFF, OUT, ROOT, degrees, development, logistic, sample


def route_grid(scene, origin, eye, targets):
    angles = np.arange(8) * np.pi / 4
    direction = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], 1).astype("f")
    side = direction[:, [1, 0, 2]] * [-1, 1, 0]
    step = direction[:, None] * np.arange(20, 121, 20)[None, :, None]
    dest = origin[:, None, None, :] + step

    def test(start, end):
        return clear(scene, np.broadcast_to(start, dest.shape).reshape(-1, 3), end.reshape(-1, 3)).reshape(
            dest.shape[:-1]
        )

    hidden = ~(
        test(eye[:, None, None, :], targets[:, None, None, 0, :] + step)
        | test(eye[:, None, None, :], targets[:, None, None, 1, :] + step)
    )
    valid = ~test(dest + [0, 0, 18], dest - [0, 0, 24])
    for width in [-12, 0, 12]:
        for height in [18, 46]:
            shift = side[:, None] * width + [0, 0, height]
            valid &= test(origin[:, None, None, :] + shift, dest + shift)
    return hidden, hidden & np.logical_and.accumulate(valid, axis=2)


def route_features(mask, delta):
    dist = np.where(mask, np.arange(20, 121, 20), 999).min(2)
    angles = np.arange(8) * np.pi / 4
    unit = np.stack([np.cos(angles), np.sin(angles)], 1)
    toward = (delta[:, :2] @ unit.T) / 27
    access = np.where(dist < 999, np.exp(-dist / 60), 0)
    return np.c_[
        access.max(1), access.mean(1), (access * toward.clip(0, 1)).max(1), (access * (-toward).clip(0, 1)).max(1)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", action="store_true")
    parser.add_argument("--returning", action="store_true")
    args = parser.parse_args()
    returning = args.returning
    routes = args.routes or returning
    stem = "worldrelaypeekshotroute16" if routes else "worldrelaypeekshotpressure16"
    if returning:
        stem = "worldrelaypeekshotreturn16"
    allshots = sample()
    meta = development()[0]
    parts = []
    ix = np.searchsorted(OFF, [-16, -8, -1, 16, 32])
    np.testing.assert_array_equal(OFF[ix], [-16, -8, -1, 16, 32])
    for name in sorted((meta.series.astype(str) + "/" + meta.demo).unique()):
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            parts.append((f["r"], f["i"], f["t"], f["remaining"], f["x"][:, ix]))
    key, i, t, remaining, poses = [np.concatenate(v) for v in zip(*parts)]
    np.testing.assert_array_equal(key[allshots.shot_id], allshots.key)
    d = allshots[allshots.line & (allshots.flash < 0.1) & (allshots.error <= 5)].reset_index(drop=True)
    ids = d.shot_id.to_numpy()
    a = i[ids]
    b = d.candidate.to_numpy()
    tick = t[ids]
    r = np.arange(len(d))
    earlier, old, x, mid, end = poses[ids].transpose(1, 0, 2, 3)
    assert (old[r, b, 5] > 0).all()
    prior = np.zeros((len(d), 3), bool)
    for g in d.groupby("key").indices.values():
        for k in g:
            peer = g[(a[g] != a[k]) & (a[g] // 5 == a[k] // 5) & (tick[g] < tick[k]) & (tick[g] >= tick[k] - 16)]
            same = peer[b[peer] == b[k]]
            prior[k] = [len(peer) > 0, len(same) > 0, d.hit.iloc[same].any()]
    any_peer, shared, peer_hit = prior.T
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
    counts = []
    groups = [
        ("all", r >= 0),
        ("solo", ~any_peer),
        ("different", any_peer & ~shared),
        ("shared", shared),
        ("shared_no_prior_hit", shared & ~peer_hit),
        ("shared_no_current_hit", shared & ~d.hit.to_numpy()),
        ("shared_no_either", shared & ~peer_hit & ~d.hit.to_numpy()),
    ]
    if routes:
        dist = np.where(feasible, np.arange(20, 121, 20), 999).min((1, 2))
        groups = [
            ("all", r >= 0),
            ("near", dist <= 40),
            ("middle", (dist > 40) & (dist <= 80)),
            ("far", (dist > 80) & (dist <= 120)),
            ("no_route", dist == 999),
            ("unchecked_only", (dist == 999) & hidden.any((1, 2))),
        ]
    if returning:
        assert (earlier[r, b, 5] > 0).all()
        start = x[r, b, :2]
        pre = (old[r, b, :2] - earlier[r, b, :2]) * 7 / 8
        norm = np.linalg.norm(delta[:, :2], axis=1)
        heading = delta[:, :2] / norm[:, None].clip(min=1)
        prior_signed = (pre * heading).sum(1)
        prior_speed = np.linalg.norm(pre, axis=1)
        brake = prior_signed - norm
        moving = norm >= 8
        leaving = ~rays[:, 6:8].any(1) | ~rays[:, 8:10].any(1)
        back = ((end[r, b, :2] - start) * heading).sum(1) <= -12
        reverse = cover & moving & back
        held = reverse & (mid[r, b, 5] > 0) & ~rays[:, 10:12].any(1)
        groups = [
            ("all", r >= 0),
            ("moving", moving),
            ("leaving", leaving & moving),
            ("braking", leaving & moving & (brake >= 4)),
            ("not_braking", leaving & moving & (brake < 4)),
            ("already_exposed", ~leaving & moving),
        ]
    for label, m in groups:
        counts.append(
            dict(
                group=label,
                n=m.sum(),
                rounds=d.key[m].nunique(),
                projected=projected[m].sum(),
                cover=cover[m].sum(),
                unexpected_cover=(cover & ~projected & m).sum(),
                dead=dead[m].sum(),
                short=(~valid & m).sum(),
                hit=d.hit[m].sum(),
                **(dict(reversal=reverse[m].sum(), held=held[m].sum()) if returning else {}),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    base = np.c_[
        np.ones(len(d)),
        d.error / 5,
        np.log1p(d.distance / 100),
        d.speed.clip(0, 40) / 25,
        d.scope,
        x[r, b, 5] / 100,
        x[r, b, 6] / 100,
        np.linalg.norm(delta, axis=1) / 25,
        projected,
        np.exp(-degrees(x)[r, b, a] / 15),
        x[r, b, 14] >= 0.1,
        a < 5,
        any_peer,
    ]
    designs = dict(base=base, shared=np.c_[base, shared], damage=np.c_[base, shared, peer_hit])
    if routes:
        checked = route_features(feasible, delta)
        unchecked = route_features(hidden, delta)
        designs = dict(
            base=base,
            unchecked=np.c_[base, unchecked],
            combined=np.c_[base, unchecked, checked],
            distance=np.c_[base, checked[:, :2]],
            toward=np.c_[base, checked[:, :3]],
            away=np.c_[base, checked[:, [0, 1, 3]]],
            both=np.c_[base, checked],
        )
    tasks = [("cover", cover), ("death", dead)]
    if returning:
        current = designs["combined"]
        timing = np.c_[prior_speed / 25, brake / 25, prior_signed / 25, brake >= 4]
        history = np.c_[leaving, ~rays[:, 8:10].any(1), leaving * norm / 25]
        designs = dict(
            base=current,
            brake=np.c_[current, timing],
            history=np.c_[current, history],
            both=np.c_[current, timing, history],
        )
        tasks.extend([("reverse", reverse), ("held", held)])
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
                        shared_prediction=p[shared].mean(),
                        top100=y[top].sum(),
                        forecast=p[top].mean(),
                        coverage=y[top].sum() / y.sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()

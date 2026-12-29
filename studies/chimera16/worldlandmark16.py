"""Static site approach pre-aim. Spectator development forecasts."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from worldfirstcal16 import OUT, evaluate, main, report
from worldsiteaccess16 import distances, features, graph, sites
from worldwatch16 import design, rotate


def landmarks(points, adj, roots):
    d, p, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
    nodes = np.flatnonzero(np.isfinite(d) & (d > 600))
    for _ in range(len(d)):
        active = d[nodes] > 350
        if not active.any():
            break
        nodes[active] = p[nodes[active]]
        assert (nodes >= 0).all()
    assert (d[nodes] <= 350).all()
    count = np.bincount(nodes, minlength=len(d))
    candidates = []
    for j in np.argsort(-count, kind="stable"):
        if not count[j] or len(candidates) == 8:
            break
        if all(np.linalg.norm(points[j] - points[k]) >= 160 for k in candidates):
            candidates.append(j)
    assert candidates
    center = points[roots].mean(0)
    return np.vstack([points[roots][np.argmin(np.linalg.norm(points[roots] - center, axis=1))], points[candidates]])


def forward(x):
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def measure(frame, now, *, history=None):
    if history is not None:
        tracks = np.zeros((len(now), 10, 2, 4))
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    live = now[:, :, 5] > 0
    peer = rotate(live)
    result = np.zeros((len(now), 10, 2, 5))
    for name, ix in frame.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        tri = np.fromfile(folder / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        u, i = np.where(live[ix])
        r = ix[u]
        eye = now[r, i, :3].copy()
        eye[:, 2] += 64 - 18 * now[r, i, 11]
        for j, roots in enumerate(sites(name, tree.data, info["de_" + name])):
            target = landmarks(tree.data, adj, roots) + np.array([0, 0, 55])
            delta = target[None] - eye[:, None]
            length = np.linalg.norm(delta, axis=2)
            allowed = (length >= 100) & (length <= 2500)
            a, b = np.where(allowed)
            sight = np.zeros_like(allowed)
            sight[a, b] = clear(scene, eye[a], target[b])
            unit = delta / length.clip(min=1)[:, :, None]

            def score(slot, r=r, unit=unit, allowed=allowed):
                dot = (forward(now[r, slot])[:, None] * unit).sum(2)
                return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 16) * allowed

            aim = score(i)
            if history is not None:
                # Hold current eye and static sight fixed to isolate rotation.
                earlier = []
                for x in history:
                    dot = (forward(x[r, i])[:, None] * unit).sum(2)
                    earlier.append(np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 16) * sight * allowed)
                old, mid = earlier
                focus = aim * sight
                tracks[r, i, j] = np.stack(
                    [focus, np.minimum(np.minimum(old, mid), focus), focus * (1 - old), focus * (1 - mid)], axis=2
                )[:, 1:].max(1)
                continue
            swap = score(peer[r, i])
            result[r, i, j] = np.c_[
                aim[:, 0],
                aim[:, 1:].max(1),
                sight[:, 1:].any(1),
                (aim * sight)[:, 1:].max(1),
                (swap * sight)[:, 1:].max(1),
            ]
        del mesh, scene, tri
    if history is not None:
        return tracks.max(2)
    best = result.max(2)
    print(
        "live / approach exposed / within 16",
        live.sum(),
        best[:, :, 2].sum(),
        (best[:, :, 3] >= np.exp(-1)).sum(),
        flush=True,
    )

    def pool(x):
        return np.stack([x.sum(1), x.max(1), np.sort(x, axis=1)[:, -2]], axis=2)

    return (pool(best[:, :5]) - pool(best[:, 5:])).transpose(1, 0, 2)


def compare(
    rows, first, route, inputs, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    sign = 2 * state[:, 1] - 1
    base = np.c_[state, np.log(number[0]), np.log(number[1])]
    pressure = np.c_[base, first, first * sign, np.column_stack(features(route)) * sign[:, None]]
    bank = dict(
        base=base, pressure=pressure, **{name: np.c_[pressure, sign[:, None] * x] for name, x in inputs.items()}
    )
    refs = dict(
        context="pressure",
        combined="context",
        center="context",
        approach="context",
        access="context",
        visible="context",
        swap="visible",
        full="combined",
        adjusted="access",
    )
    report(rows, first, state[:, 1], split, fold, series, p, flags, target, mix, win, bank, refs)


def run(frame, k, stop, g, a, truth, models, now, age):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    rows = []
    route = distances(frame, now)[0]
    old = design(frame, now, age)
    center, approach, access, visible, swap = measure(frame, now)
    c = old["context"]
    inputs = dict(
        context=c,
        combined=old["combined"],
        center=np.c_[c, center],
        approach=np.c_[c, approach],
        access=np.c_[c, access],
        visible=np.c_[c, visible],
        swap=np.c_[c, swap],
        full=np.c_[old["combined"], visible],
        adjusted=np.c_[c, access, visible],
    )
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, route, inputs))
    pd.DataFrame(rows).to_csv(OUT / "worldlandmark16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)

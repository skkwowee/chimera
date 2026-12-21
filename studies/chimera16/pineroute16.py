"""Static radar route discontinuities and CT rotations in development.

Use the northcover16 remote candidate set on the CT side. Both teams
are live and unplanted one second after a preplant firearm injury. Use
the footprint closer by route to the original carrier as fixed target.
Candidates are CTs >=900 from both protagonists at injury, alive and
outside 650 route units at forecast. Measure route changes in the nine
8-tick samples from injury through forecast. Carry missing interior
positions forward. A spike exceeds 300 route units in one step despite
<50 units of displacement. Counts may repeat a fight. The node columns
count raw spikes involving a blocked connection to the nearest node,
>80 vertical mismatch, raw fallback, or lack of any usable open node
on either end. Floor gap counts forecast positions >=140 vertical units
from the nearest 3D target node. Direct short counts those within
650 straight-line units despite failing by route.

Nav reproduces directed center graph distance with a straight-line
lower bound. Fallback when unreachable or snap >=180 is straight-line
distance. Blend is the average over up to 12 nearby valid centers with
Gaussian weights. Level additionally requires vertical gap <=80. Open
also requires a static ray 40 units above both feet and node. If no
node qualifies keep Nav. Project integrates motion along the bearing
to the third graph successor, using the nearest open candidate or
nearest by distance. Median and smooth take median pairwise slopes of
Nav and Open. Track transports previous Open estimates to the present
using projected motion, then takes a trailing median. These heuristics
can miss jumps and ladders. A short physical step can truly cross a
one-way ledge. A spike is not proof of an erroneous edge.

Predict presence four seconds later at exactly injury+320, alive in
ongoing play. Entry is the original <=650 Nav threshold. Physical uses
horizontal <=500 and vertical <=100 to the nearest 3D footprint node.
Clear means <=650 straight-line and a clear static ray to that node.
Clear is a geometry proxy, not player vision. All tasks train on the
same Nav candidates. Physical and Clear report only candidates outside
that respective target at forecast. No future positions enter features.
Geometry appends physical progress toward site center, height, ray and
snap diagnostics to Nav. Full also adds Project. Swap rotates only
the Project block among eligible same-side players. Held fits exclude
both teams, event and map. First selects the first eligible Nav clock
per round. Weight series then rounds then player observations equally.
Paired intervals resample series at fixed predictions. Nuke has only
eight series. First alerts are one named candidate per round per task.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from gapfresh16 import rotate
from gapradar16 import sites
from havenbomb16 import logistic
from history16 import OUT, development
from leanwarn16 import first
from northcover16 import load, setup
from order16 import weights
from pairpaths16 import graph
from refugegrid16 import read as raw
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sight16 import TriangleMesh, clear, rtcore_scene

FILE = OUT / "pineroute-local.npz"


def norm(t):
    return np.linalg.norm(t, axis=-1)


def estimate(m, xyz, focus, settings):
    folder = Path.home() / ".awpy"
    tree, adj = graph(folder / "navs" / f"de_{m}.json")
    tri = np.fromfile(folder / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)

    def ray(start, end, scene=scene):
        offset = np.array([0, 0, 40], float)
        return clear(scene, start + offset, end + offset)

    stats = {
        k: np.zeros(len(xyz))
        for k in [
            "nav",
            "blend",
            "open",
            "direct",
            "height",
            "blocked",
            "snap",
            "missing",
            "occluded",
            "high",
            "masked",
            "level",
            "floor",
            "xy",
        ]
    }
    direction = np.zeros_like(xyz)
    for site, roots in enumerate(sites(m, tree.data, settings)):
        ids = np.flatnonzero(focus == site)
        if not len(ids):
            continue
        p = xyz[ids]
        gap, idx = tree.query(p, k=12)
        points = tree.data[idx]
        dz = abs(points[:, :, 2] - p[:, None, 2])
        unobstructed = ray(np.repeat(p, 12, axis=0), points.reshape(-1, 3)).reshape(len(p), 12)
        goal = tree.data[roots]
        direct, nearest = cKDTree(goal).query(p)
        delta = p - goal[nearest]
        lengths, pred, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
        length = lengths[idx]
        valid = (gap < 180) & np.isfinite(length)
        nav = np.where(valid[:, 0], np.maximum(length[:, 0], direct), direct)
        allowed = valid & (dz <= 80) & unobstructed

        def blend(mask, gap=gap, length=length, direct=direct, nav=nav):
            weight = mask * np.exp(-((gap / 85) ** 2))
            mass = weight.sum(1)
            return np.where(
                mass > 0,
                (weight * np.maximum(np.where(mask, length, 0.0), direct[:, None])).sum(1) / mass.clip(min=1e-8),
                nav,
            )

        best = np.where(allowed, gap, np.inf).argmin(1)
        node = idx[np.arange(len(p)), best]
        for _ in range(3):
            node = np.where(pred[node] >= 0, pred[node], node)
        step = tree.data[node] - p
        direction[ids] = step / norm(step)[:, None].clip(min=1)
        for name, value in dict(
            nav=nav,
            blend=blend(valid),
            open=blend(allowed),
            direct=direct,
            height=abs(delta[:, 2]),
            blocked=~ray(p, goal[nearest]),
            snap=gap[:, 0],
            missing=~valid[:, 0],
            occluded=~unobstructed[:, 0],
            high=dz[:, 0] > 80,
            masked=~allowed.any(1),
            level=blend(valid & (dz <= 80)),
            floor=goal[nearest, 2],
            xy=norm(delta[:, :2]),
        ).items():
            stats[name][ids] = value
    del mesh, scene, tri
    return dict(**stats, direction=direction)


def cache(d, z, w, g, use):
    valid = use[:, None] & g["remote"] & (np.arange(10) >= 5)
    u, j = np.where(valid)
    r = z["r"][u]
    focus = g["focus"][u]
    if FILE.exists():
        with np.load(FILE) as f:
            for k, value in dict(u=u, j=j, r=r, tick=z["tick"][u], focus=focus).items():
                np.testing.assert_array_equal(f[k], value)
            return dict(f)
    ref = raw()

    def idx(t):
        return pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "i", "j")])

    loc = idx(ref).get_indexer(idx(z))[u]
    assert (loc >= 0).all()
    ticks = np.r_[np.arange(0, 65, 8), 320]
    key = np.searchsorted(ref["off"], ticks)
    np.testing.assert_array_equal(ref["off"][key], ticks)
    x = ref["x"][loc[:, None], key[None], j[:, None]]
    np.testing.assert_array_equal(w["x"][u, 4, j], x[:, 8])
    print("missing", np.sum(x[:, :9, 5] <= 0, axis=0), flush=True)
    assert (x[:, 0, 5] > 0).all()
    for age in range(1, 9):
        missing = x[:, age, 5] <= 0
        x[missing, age] = x[missing, age - 1]
    info = json.loads((Path.home() / ".awpy/maps/map-data.json").read_text())
    out = dict(u=u, j=j, r=r, tick=z["tick"][u], focus=focus, x=x)
    for name, ids in d.iloc[r].groupby("map").indices.items():
        pos = x[ids, :, :3].reshape(-1, 3)
        items = estimate(name, pos, np.repeat(focus[ids], len(ticks)), info["de_" + name])
        for k, value in items.items():
            shape = (len(r), len(ticks), *value.shape[1:])
            if k not in out:
                out[k] = np.zeros(shape, dtype="f")
            out[k][ids] = value.reshape(len(ids), *shape[1:])
        print(name, len(ids), flush=True)
    np.testing.assert_allclose(
        out["nav"][:, [0, 4, 8]], g["dist"][u[:, None], np.array([2, 3, 4]), j[:, None]], atol=0.01
    )
    np.savez_compressed(FILE, **out)
    return out


def diagnostics(frame, h):
    rows = []
    step = norm(np.diff(h["x"][:, :9, :3], axis=1))
    jump = abs(np.diff(h["nav"][:, :9], axis=1))
    flag = (jump > 300) & (step < 50)

    def nearby(k):
        return (h[k][:, 1:9] > 0) | (h[k][:, :8] > 0)

    masks = {k: nearby(k) for k in ("occluded", "high", "missing", "masked")}
    for name, take in [("all", np.arange(len(frame))), *frame.groupby("map").indices.items()]:
        f = flag[take]
        row = dict(
            group=name,
            task="audit",
            n=len(take),
            steps=f.size,
            spikes=f.sum(),
            affected=f.any(1).sum(),
            maximum=jump[take].max(),
            physical_max=step[take].max(),
        )
        for key in ("blend", "open", "level", "direct"):
            row[key] = ((abs(np.diff(h[key][take, :9], axis=1)) > 300) & (step[take] < 50)).sum()
        for key, m in masks.items():
            row["node_" + key] = (f & m[take]).sum()
        row["floor_gap"] = (h["height"][take, 8] >= 140).sum()
        row["direct_short"] = ((h["direct"][take, 8] <= 650) & (h["nav"][take, 8] > 650)).sum()
        rows.append(row)
        if name in ("all", "nuke"):
            i, j = np.unravel_index(np.argmax(jump[take] * (step[take] < 50)), f.shape)
            m = take[i]
            print(
                "jump",
                name,
                frame.iloc[m][["series", "demo", "round"]].to_dict(),
                h["tick"][m] + j * 8,
                h["j"][m],
                h["focus"][m],
                step[m, j],
                {k: h[k][m, j : j + 2] for k in ("nav", "blend", "open", "direct", "occluded", "missing", "high")},
                flush=True,
            )
    return rows, flag.any(1)


def models(d, z, w, g, h):
    u = h["u"]
    j = h["j"]
    v = np.arange(len(j))
    pos = h["x"][:, :9, :3]
    live = w["x"][:, 4, :, 5] > 0
    site = g["focus"]
    side = np.arange(10) >= 5
    prox = live * np.exp(-g["dist"][:, 4] / 750)
    with np.load(OUT / "grovebomb-local.npz") as f:
        center = f["center"][u, site[u]]
    with np.load(OUT / "grovegrid-local.npz") as f:
        times = f["times"][u, j]
    goal = center[:, None] - pos
    yaw = np.arctan2(goal[:, :, 1], goal[:, :, 0])
    face = np.cos(yaw - np.deg2rad(h["x"][:, :9, 3]))
    motion = np.diff(pos, axis=1)
    speed = norm(pos[:, 8, :2] - pos[:, 0, :2]).clip(0, 260) / 260
    end = h["x"][:, 8]
    far = norm(w["x"][u, 4, :, :3] - end[:, None, :3])
    ally = (np.exp(-far / 750) * side * live[u] * (j[:, None] != np.arange(10))).max(1)
    enemy = (np.exp(-far / 750) * ~side * live[u]).max(1)
    alt = w["dist"][u, 4, j, 1 - site[u]]
    common = np.c_[
        alt / 2000,
        face[:, 8],
        (z["tick"][u] - z["start"][u]) / 6400,
        end[:, 5] / 100,
        end[:, 7] / 5000,
        ally,
        enemy,
        (w["inv"][:, :, 0] * prox).sum(1)[u],
        prox[u, :5].sum(1),
        prox[u, 5:].sum(1),
        live[u, :5].sum(1),
        live[u, 5:].sum(1),
        z["ours"][u, j],
        z["died"][u, z["j"][u]] <= 64,
        times <= 64,
    ]

    def block(path, progress=None):
        end = path[:, 8]
        meter = ((end - 650) / 500).clip(-1, 3)
        loc = np.exp(-meter)
        if progress is None:
            progress = np.c_[path[:, 0] - end, path[:, 4] - end]
        adv = (progress[:, 0] / 260).clip(-1, 1)
        late = (progress[:, 1] / 130).clip(-1, 1)
        reach = (meter - 1.4 * late).clip(-1, 2)
        return np.c_[
            end / 2500,
            meter,
            loc,
            loc**2,
            face[:, 8] * loc,
            adv,
            late,
            late - adv,
            speed,
            face[:, 8] - face[:, 0],
            adv * loc,
            late * loc,
            late * face[:, 8],
            reach,
            reach.clip(0),
        ]

    def slope(path):
        # Median of all slopes across two or more frames.
        rates = []
        for start in (0, 4):
            a, b = np.triu_indices(9 - start, 2)
            rates.append(np.median((path[:, a + start] - path[:, b + start]) / (b - a), axis=1) * (8 - start))
        return np.column_stack(rates)

    def integrated(direction):
        step = (motion * direction[:, :8]).sum(2).clip(-33, 33)
        return np.c_[step.sum(1), step[:, 4:].sum(1)]

    heading = goal / norm(goal)[:, :, None].clip(min=1)
    phys = integrated(heading)
    nav = h["nav"]
    altdata = np.c_[
        h["height"][:, 8] / 250,
        h["blocked"][:, 8],
        h["occluded"][:, 8],
        h["snap"][:, 8] / 200,
        h["missing"][:, 8],
        h["high"][:, 8],
        (nav[:, 8] - h["direct"][:, 8]) / 1200,
    ]
    point = block(h["direct"], phys)
    directed = block(h["open"], integrated(h["direction"]))
    X = {k: np.c_[common, block(h[k])] for k in ("nav", "blend", "level", "open", "direct")}
    X["median"] = np.c_[common, block(nav, slope(nav))]
    X["smooth"] = np.c_[common, block(h["open"], slope(h["open"]))]
    X["project"] = np.c_[common, directed]
    step = (motion * h["direction"][:, :8]).sum(2).clip(-33, 33)
    travelled = np.c_[np.zeros(len(u)), step.cumsum(1)]
    track = np.zeros_like(travelled)
    for q in range(9):
        win = slice(max(q - 4, 0), q + 1)
        track[:, q] = np.maximum(
            h["direct"][:, q], np.median(h["open"][:, win] + travelled[:, win], axis=1) - travelled[:, q]
        )
    X["track"] = np.c_[common, block(track)]
    X["radial"] = np.c_[X["nav"], point]
    X["floor"] = np.c_[X["radial"], altdata[:, :2]]
    X["physical"] = np.c_[common, point, altdata[:, :2]]
    X["geometry"] = np.c_[X["nav"], point, altdata]
    X["full"] = np.c_[X["geometry"], directed]
    # Rotate direction features among eligible remote CT players.
    valid = np.zeros_like(live)
    valid[u, j] = True
    index = np.full(live.shape, -1)
    index[u, j] = v
    other = index[u, rotate(valid)[u, j]]
    assert np.all(other >= 0)
    X["swap"] = np.c_[X["geometry"], directed[other]]
    alive = (h["x"][:, 9, 5] > 0) & (z["remaining"][u] >= 320)
    y = dict(
        entry=alive & (nav[:, 9] <= 650),
        physical=alive & (h["xy"][:, 9] <= 500) & (h["height"][:, 9] <= 100),
        clear=alive & (h["direct"][:, 9] <= 650) & (h["blocked"][:, 9] == 0),
    )
    return X, y


def fit(z, h, X, y):
    u = h["u"]
    Y = np.column_stack(list(y.values())).astype(float)
    with np.load(OUT / "estuarybank-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        folds = f["strict_train"], f["strict_test"]
    p = {k: np.full_like(Y, np.nan) for k in X}
    for n, (a, b) in enumerate(zip(*folds, strict=True)):
        tr = a[u]
        te = b[u]
        if not te.any():
            continue
        for name, data in X.items():
            p[name][te] = logistic(data[tr], Y[tr], data[te])
        if n % 20 == 0:
            print("fit", n, flush=True)
    assert all(np.isfinite(t).all() for t in p.values())
    return {k: dict(zip(y, val.T, strict=True)) for k, val in p.items()}


def summarize(frame, h, p, y, affected, rows):
    nuke = frame["map"].to_numpy() == "nuke"
    valid = first(np.ones(len(frame), bool), h["r"], h["tick"])
    early = np.isin(h["u"], h["u"][valid])
    outside = (h["xy"][:, 8] > 500) | (h["height"][:, 8] > 100)
    groups = {
        "all": np.ones(len(frame), bool),
        "nuke": nuke,
        "rest": ~nuke,
        "first": early,
        "spike": affected,
        "high": h["height"][:, 8] >= 140,
        "blocked": h["blocked"][:, 8] > 0,
    }
    for task, target in y.items():
        eligibility = (
            outside
            if task == "physical"
            else ((h["blocked"][:, 8] > 0) | (h["direct"][:, 8] > 650) if task == "clear" else True)
        )
        for label, mask in groups.items():
            idx = np.flatnonzero(mask & eligibility)
            if len(idx) < 20:
                continue
            f = frame.iloc[idx].reset_index(drop=True)
            wt = weights(f)
            truth = target[idx]
            pairs = [("nav", k) for k in ("blend", "open", "median", "project", "geometry", "full")]
            if label in ("all", "nuke"):
                pairs.extend(
                    [("nav", k) for k in ("level", "smooth", "direct", "physical", "radial", "floor", "track")]
                )
                pairs.extend([("radial", "floor"), ("floor", "geometry"), ("geometry", "full"), ("swap", "full")])
            for base, name in pairs:
                a = (p[base][task][idx] - truth) ** 2
                b = (p[name][task][idx] - truth) ** 2
                ci = compare(f, a - b, wt)
                rows.append(
                    dict(
                        task=task,
                        group=label,
                        n=len(idx),
                        events=truth.sum(),
                        rate=wt @ truth,
                        mean=wt @ p[name][task][idx],
                        base=base,
                        model=name,
                        start=wt @ a,
                        brier=wt @ b,
                        gain=wt @ (a - b),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
        for key in ("nav", "open", "full", "geometry"):
            pred = p[key][task]
            rank = np.lexsort((h["j"], -pred, h["u"]))
            if task != "entry":
                rank = rank[eligibility[rank]]
            top = rank[np.unique(h["u"][rank], return_index=True)[1]]
            for cut in (0.25, 0.4, 0.6):
                ids = first(np.isin(np.arange(len(pred)), top) & (pred >= cut), h["r"], h["tick"])
                if not len(ids):
                    continue
                rows.append(
                    dict(
                        task=task,
                        group="alert",
                        model=key,
                        n=len(ids),
                        events=target[ids].sum(),
                        rate=target[ids].mean(),
                        mean=pred[ids].mean(),
                        threshold=cut,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pineroute.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.group == "all") & table.model.isin(["open", "blend", "geometry", "full", "project", "median"]),
            ["task", "base", "model", "n", "events", "start", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z = read()
    w = load(d, z)
    _, _, use, g = setup(d, z, w)
    h = cache(d, z, w, g, use)
    frame = d.iloc[h["r"]].reset_index(drop=True)
    rows, flag = diagnostics(frame, h)
    X, y = models(d, z, w, g, h)
    print(len(h["u"]), {k: v.sum() for k, v in y.items()}, flush=True)
    assert all(np.isfinite(v).all() for v in X.values())
    p = fit(z, h, X, y)
    for m in ("nuke", "mirage"):
        for correct in (True, False):
            ids = np.flatnonzero((frame["map"].to_numpy() == m) & (y["entry"] == correct))
            cur = ids[(p["geometry"]["entry"][ids] - p["nav"]["entry"][ids]).argmax()]
            print(
                "example",
                m,
                correct,
                frame.iloc[cur][["series", "demo", "round"]].to_dict(),
                h["tick"][cur],
                h["j"][cur],
                h["focus"][cur],
                h["nav"][cur, [0, 4, 8, 9]],
                h["direct"][cur, [0, 4, 8, 9]],
                p["geometry"]["entry"][cur],
                p["nav"]["entry"][cur],
                flush=True,
            )
    summarize(frame, h, p, y, flag, rows)


if __name__ == "__main__":
    main()

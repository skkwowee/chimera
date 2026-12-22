"""Elderberry. At an opposing firearm kill, can a T contest a defuse?

Fixed primary before scoring. Strict postplant T win Brier of Race vs
Dahlia Access. Keep Access unchanged outside the postplant risk set.
All models use only the kill tick and earlier observations. Same legal
training folds refit Access and add a ridge logit correction trained
only on postplant kills with the in-sample Access offset. Held values
serve only as comparison and an exact reproduction check.

The target point is the planting player's recorded location, with a
torso 45 units above. Estimate CT completion from directed route, kit
and any observed ongoing defuse. For a potential T interruption take
the shortest directed route to a nav center within 2,200 units having
a torso line clear of static geometry and current smoke. Include the
current eye as a candidate. Discount for facing, flash, readiness and
CT pressure. This is an observational proxy. It assumes current smoke
persists, ignores changing motion plans and cannot establish actual
sight, intent, a reachable firing position or a guaranteed interruption.

Exploratory variants after primary scoring. Fade allows a shot from
a static opening once all known active smoke reaches a nominal 18 s
lifetime, using only smoke starts and ends through the forecast tick.
Pickup tries a straight detour to a teammate who had a kit at plant
and has since died, using their last live position. This can overstate
availability or miss other pickups. Physics replaces Clock after all
Ts die with an assumed logistic timing error centered on the defuse
deadline. Detour does the same allowing the hypothetical kit pickup.
Straight and Swapped substitute direct travel and cycled kits in that
same physical forecast. These heuristic odds omit deliberate saves and bomb-location error.

Clock uses only CT finish and time pressure. Direct replaces directed
routes with straight-line distances. Wall ignores smoke. Still ignores
motion. Kit cycles defuse kits among live defenders. Blind ignores
elapsed defuse progress. Controls refit on the same folds. Intervals
resample series with forecasts fixed. Development panels overlap. One
first postplant kill per planted round, ties by input order. Some clocks
have no surviving T. These are scored separately as well as jointly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dahliavalue16 import (
    CACHE,
    ITEM,
    OUT,
    design,
    design_inputs,
    development,
    evaluate,
    first,
    fit,
    folds,
    ground,
    intercept,
    read,
)
from fuseclock16 import rounds
from gapfresh16 import rotate
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

CACHE_LINE = OUT / "elderberryvalue-grid-local.npz"


def history(z, d):
    r = z["r"]
    ids = np.flatnonzero(z["open"] & z["plant"])
    tick = z["tick"][ids]
    k = r[ids]
    bomb = np.zeros((len(ids), 3))
    age = np.full(len(ids), -1.0)
    used = np.zeros((len(ids), 10))
    x = z["x"][ids, 1]
    with np.load(OUT / "fusekit-local.npz") as f:
        initial = np.zeros((len(d), 10), bool)
        initial[f["r"]] = f["kit"][:, -1]
    box = np.zeros((len(ids), 10, 3))
    free = np.zeros((len(ids), 10), bool)
    for key, start, loc, frames, _ in rounds(d):
        for j in np.flatnonzero(k == key):
            a = int(tick[j] - start)
            assert a >= 0
            age[j] = a / 64
            bomb[j] = loc
            past = frames[: a + 1]
            np.testing.assert_array_equal(past[-1, :, 0], x[j, :, 5])
            for car in np.flatnonzero(initial[key] & (x[j, :, 5] == 0)):
                before = np.flatnonzero(past[:, car, 0] > 0)
                if len(before):
                    box[j, car] = past[before[-1], car, 2:5]
                    free[j, car] = True
            for i in np.flatnonzero((x[j, :, 12] > 0) & (x[j, :, 5] > 0)):
                off = np.flatnonzero(past[:, i, 1] == 0)
                used[j, i] = (a - (off[-1] + 1 if len(off) else 0)) / 64
    assert (age >= 0).all()
    print(
        "post, defusing, started earlier, max age",
        len(ids),
        (x[:, :, 12] > 0).any(1).sum(),
        (used > 0).any(1).sum(),
        age.max(),
        flush=True,
    )
    return ids, bomb, age, used, box, free


def geometry(z, ix, bomb):
    frame = z["frame"].iloc[ix].reset_index(drop=True).copy()
    frame["seconds"] = z["seconds"][ix]
    smoke = clouds(frame)
    x = z["x"][ix, 1].astype(float)
    live = x[:, :, 5] > 0
    pos = x[:, :, :3]
    n = len(ix)
    result = {k: np.zeros((n, 10)) for k in ["site", "wall", "veil", "direct", "clear", "static", "fallback"]}
    for arena, rows in frame.groupby("map").indices.items():
        root = Path.home() / ".awpy"
        tree, adj = graph(root / "navs" / f"de_{arena}.json")
        tri = np.fromfile(root / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        centers = tree.data
        # Compute scene lines only for living players and potential firing points.
        r, i = np.where(live[rows])
        j = rows[r]
        start = pos[j, i].copy()
        start[:, 2] += 64 - 18 * x[j, i, 11]
        stop = bomb[j] + [0, 0, 45]
        open_ray = clear(scene, start, stop)
        result["static"][j, i] = open_ray
        result["clear"][j, i] = open_ray & ~obscured(smoke, j, start, stop)
        previous = None
        # Target is constant within a round. Reuse valid line origins.
        for row in rows:
            point = bomb[row]
            if previous is None or not np.array_equal(previous, point):
                err, target = tree.query(point)
                near = np.where(np.linalg.norm(centers - point, axis=1) <= 2200)[0]
                eyes = centers[near] + [0, 0, 64]
                chest = np.broadcast_to(point + [0, 0, 45], eyes.shape)
                valid = clear(scene, eyes, chest)
                wall = near[valid]
                eye = eyes[valid]
                chest = chest[valid]
                previous = point.copy()
            good = live[row]
            slots = np.where(good)[0]
            if not len(slots):
                continue
            xyz = pos[row, good]
            snap, origin = tree.query(xyz)
            cost = dijkstra(adj, indices=origin)
            straight = np.linalg.norm(xyz - point, axis=1)
            valid = (err < 180) & (snap < 180) & np.isfinite(cost[:, target])
            route = np.where(valid, np.maximum(straight, cost[:, target]), straight)
            result["site"][row, good] = route
            result["fallback"][row, good] = ~valid
            cover = wall if not len(wall) else wall[~obscured(smoke, np.full(len(wall), row), eye, chest)]
            for key, nodes in [("wall", wall), ("veil", cover), ("direct", cover)]:
                # No candidate means a censored distance, not an immediate shot.
                gap = np.linalg.norm(xyz[:, None] - centers[nodes], axis=2)
                if key != "direct":
                    gap = np.maximum(gap, cost[:, nodes])
                    gap[snap >= 180] = np.linalg.norm(xyz[snap >= 180, None] - centers[nodes], axis=2)
                nearest = gap.min(1, initial=4000.0)
                now = result["static" if key == "wall" else "clear"][row, slots] > 0
                result[key][row, good] = np.where(now, 0.0, nearest)
        del mesh, scene, tri
    print(
        "live,fallback,static,clear",
        live.sum(),
        *(int(result[k].sum()) for k in ("fallback", "static", "clear")),
        flush=True,
    )
    return result


def prepare(z, d):
    ids, bomb, age, used, box, free = history(z, d)
    if not CACHE_LINE.exists():
        out = geometry(z, ids, bomb)
        np.savez(CACHE_LINE, kills=z["kills"][ids], bomb=bomb, **out)
    with np.load(CACHE_LINE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][ids])
        np.testing.assert_array_equal(f["bomb"], bomb)
        grid = dict(f)
    # Conservative wait for the youngest active cloud. Do not peek at
    # an expiration unless its message has already happened.
    wait = np.zeros(len(ids))
    frame = z["frame"].iloc[ids].reset_index(drop=True)
    for (series, demo), ix in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            bounds, start, end = f["rounds"], f["start"], f["end"]
        for j in ix:
            tick = z["tick"][ids[j]]
            freeze = bounds[frame["round"].iat[j] - 1, 0]
            expired = end[(end[:, 0] >= freeze) & (end[:, 0] <= tick), :2] if len(end) else []
            for entry in start:
                when, key = entry[:2]
                if freeze <= when <= tick and not any(uid == key and later >= when for later, uid in expired):
                    wait[j] = max(wait[j], 18 - (tick - when) / 64)
    return ids, bomb, age, used, grid, box, free, wait


def inputs(z, ids, bomb, age, used, grid, box, free, wait):
    x = z["x"][ids, 1].astype(float)
    old = z["x"][ids, 0].astype(float)
    live = x[:, :, 5] > 0
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (z["weapon"][ids, 1] != "")
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        has = f["fields"][ids, :, 3] & live
    peers = np.where(live, rotate(live), np.arange(10))
    points = bomb[:, None]
    straight = np.linalg.norm(x[:, :, :3] - points, axis=2)
    olddist = np.linalg.norm(old[:, :, :3] - points, axis=2)
    advance = (olddist - straight).clip(-63, 63) / 63
    direction = points[:, :, :2] - x[:, :, :2]
    yaw = np.deg2rad(x[:, :, 3])
    facing = (
        (direction[:, :, 0] * np.cos(yaw) + direction[:, :, 1] * np.sin(yaw))
        / np.linalg.norm(direction, axis=-1).clip(1)
    ).clip(-1, 1)
    ct = live[:, 5:]
    ts = live[:, :5]
    row = np.arange(len(live))
    pressure = z["geom"][ids, 1, 5:, :5, 6] * ct[:, :, None] * ts[:, None, :]
    risk = pressure.max(1)
    current = (x[:, :, 12] > 0) & live
    assert ct.any(1).all()
    direct_detour = (
        np.linalg.norm(x[:, 5:, None, :3] - box[:, None, 5:, :], axis=3)
        + np.linalg.norm(box[:, 5:, :] - points, axis=2)[:, None, :]
    )
    via = np.where(free[:, None, 5:], direct_detour, 50000).min(2)
    physical = {}

    def compute(key):
        wall = key == "wall"
        kit = has[row[:, None], peers] if key == "kit" else has
        closing = np.zeros_like(advance) if key == "still" else advance
        route = straight if key == "direct" else grid["site"]
        step = np.maximum(0, (route - 55) / 225 - 0.22 * closing)
        duration = np.where(kit, 5.0, 10.0)
        finish = np.where(current, np.maximum(0.05, duration - (0 if key == "blind" else used)), step + duration)
        arrival = np.where(ct, finish[:, 5:], 100.0)
        if key == "pickup":
            alternative = 5 + np.maximum(0, (via - 55) / 225)
            candidate = ct & ~current[:, 5:] & ~kit[:, 5:]
            arrival = np.minimum(arrival, np.where(candidate, alternative, 100.0))
        pick = arrival.argmin(1) + 5
        done = arrival.min(1)
        left = 40 - age
        slack = left - done
        available = expit((left[:, None] - arrival) / 1.5) * ct
        clock = np.c_[
            np.clip(slack, -10, 12),
            expit(-slack),
            done.clip(0, 16),
            np.log1p(available.sum(1)),
            (slack <= 0),
            used.max(1) if key != "blind" else np.zeros(len(row)),
            closing[row, pick],
            (x[row, pick, 5] / 100),
            kit[row, pick],
        ]
        physical[key] = expit((0.35 - slack) / (0.45 + 0.06 * step[row, pick]))
        if key in ("clock", "pickup"):
            return clock
        # Keep an open ray separate from estimated time to run into one.
        path = grid["wall" if wall else "direct" if key == "direct" else "veil"]
        visible = grid["static" if wall else "clear"]
        travel = np.maximum(0, path / 225 - 0.22 * closing)
        facecost = (1 - facing) * 0.18
        reloadcost = np.where(ready, 0.0, 0.38)
        contact = np.maximum(travel + facecost + reloadcost, np.minimum(5, x[:, :, 14])) + 0.18
        if key == "fade":
            run = np.maximum(0, grid["wall"] / 225 - 0.22 * closing)
            waiting = np.maximum(run + facecost + reloadcost, wait[:, None]) + 0.18
            contact = np.minimum(contact, np.maximum(waiting, np.minimum(5, x[:, :, 14]) + 0.18))
        delay = np.where(ts, contact[:, :5], 100.0)
        earliest = delay.min(1)
        race = done - earliest
        can = expit((done[:, None] - delay) * 2) * ts
        access = np.exp(-delay / 2) * ts
        aimed = (visible[:, :5] * ts * ready[:, :5]) * (0.5 + 0.5 * facing[:, :5])
        safety = 1 - risk
        active = ts.any(1)
        line = np.c_[
            np.clip(race, -5, 8) * active,
            can.max(1),
            can.sum(1),
            access.max(1),
            (access * safety).sum(1),
            aimed.max(1),
            (aimed * safety).sum(1),
            (can * (1 - x[:, :5, 5] / 100)).sum(1),
            can.max(1) * expit(-slack / 2),
            (can.max(1) * current.any(1)),
            (can * closing[:, :5]).sum(1),
            (can.max(1) * available.max(1)),
            (can * safety).max(1),
        ]
        return np.c_[clock, line]

    return {
        k: compute(k) for k in ["clock", "direct", "wall", "still", "kit", "blind", "race", "fade", "pickup"]
    }, physical


def fit_panel(z, d, s, raw, idx, extra):
    with np.load(OUT / f"dahliavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        np.testing.assert_array_equal(f["plant"], z["plant"])
        pred = {"access": f["access"]}
    for k in extra:
        pred[k] = pred["access"].copy()
    r = z["r"]
    y = d.win.to_numpy(float)
    won = np.where(z["sign"] > 0, y[r], 1 - y[r])
    with np.load(CACHE) as f:
        ids = f["codes"]
        overlap = f["overlap"]
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    seen = np.zeros(len(idx))
    for tr, te in zip(train, test, strict=True):
        if s == "clean":
            tr = tr & (overlap[np.unique(ids[te])].max(0)[ids] == 0)
        u = tr[r] & z["open"]
        a = u[idx]
        b = te[r[idx]]
        if not b.any():
            continue
        seen[b] += 1
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        regular = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(regular, y[tr], 100)) * z["sign"]
        x = intercept(design(raw["access"], u))
        beta = fit(x[u], won[u], 300, prior[u])
        base = (prior + x @ beta) * z["sign"]
        np.testing.assert_allclose(expit(base[idx[b]]), pred["access"][idx[b]], atol=1e-8)
        for key, block in extra.items():
            matrix = intercept(design(block, a))
            coef = fit(matrix[a], y[r[idx[a]]], 120, base[idx[a]])
            pred[key][idx[b]] = expit(base[idx[b]] + matrix[b] @ coef)
    np.testing.assert_array_equal(seen, 1)
    return pred


def main():
    z = read()
    ground(z)
    d, h = development()[:2]
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    idx, bomb, age, used, grid, box, free, wait = prepare(z, d)
    extra, physical = inputs(z, idx, bomb, age, used, grid, box, free, wait)
    affected = abs(physical["clock"] - physical["pickup"]) > 1e-5
    print(
        "possible kit, timing odds affected, T dead",
        free.any(1).sum(),
        affected.sum(),
        (affected & ~(z["x"][idx, 1, :5, 5] > 0).any(1)).sum(),
        flush=True,
    )
    frame = z["frame"]
    rows = []
    living = (z["x"][idx, 1, :5, 5] > 0).any(1)
    firstpost = idx[first(z["r"][idx], z["tick"][idx], -idx)]
    scopes = dict(
        post=idx,
        first=firstpost,
        open=np.flatnonzero(z["open"]),
        both=idx[living],
        wiped=idx[~living],
        late=idx[age >= 25],
        smoke=idx[(grid["static"] > grid["clear"]).any(1)],
    )
    for s in ("strict", "clean", "teams", "maps"):
        pred = fit_panel(z, d, s, raw, idx, extra)
        for name, rule in [("physics", "clock"), ("detour", "pickup"), ("swapped", "kit"), ("straight", "direct")]:
            pred[name] = pred["clock"].copy()
            pred[name][idx[~living]] = physical[rule][~living]
        if s == "strict":
            for ref, alt in [("access", "physics"), ("physics", "detour"), ("access", "race")]:
                top = np.argsort(-np.abs(pred[ref][idx] - pred[alt][idx]))[:3]
                for p in top:
                    i = idx[p]
                    print(
                        "case",
                        z["kills"][i],
                        frame["map"].iat[i],
                        frame["round"].iat[i],
                        age[p],
                        ref,
                        pred[ref][i],
                        alt,
                        pred[alt][i],
                        frame.win.iat[i],
                    )
        np.savez(OUT / f"elderberryvalue-{s}-local.npz", kills=z["kills"], ongoing=z["open"], plant=z["plant"], **pred)
        for scope, k in scopes.items():
            pairs = [("access", "race"), ("clock", "race"), ("access", "clock"), ("clock", "pickup"), ("race", "fade")]
            if scope not in ("both",):
                pairs.extend(
                    [
                        ("clock", "physics"),
                        ("physics", "detour"),
                        ("access", "physics"),
                        ("access", "detour"),
                        ("swapped", "physics"),
                        ("straight", "physics"),
                    ]
                )
            if scope in ("post", "first", "late", "both", "smoke"):
                pairs.extend(
                    [("direct", "race"), ("wall", "race"), ("kit", "race"), ("still", "race"), ("blind", "race")]
                )
            evaluate(
                rows,
                s,
                "postplant",
                scope,
                frame.iloc[k].reset_index(drop=True),
                frame.win.to_numpy(float)[k],
                {key: p[k] for key, p in pred.items()},
                pairs,
                np.ones(len(k)),
            )
            for row in rows[-len(pairs) :]:
                if scope == "post" or row["ref"] == "access":
                    print(
                        s,
                        scope,
                        len(k),
                        row["ref"],
                        row["model"],
                        *(round(row[key], 7) for key in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "elderberryvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

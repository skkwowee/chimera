"""Sugilite. Can either team contest the bombsite and its approaches?

At the Iolite read (half a second after a gun kill), compute access to
eight plant-area and sixteen perimeter nav cells per site. Race by
directed route length with an adjustment for the last 32 ticks of
displacement. Include each player's ability to cover those same cells
from their current origin using current aim, static rays, an approximate
smoke volume, ammo, reload, flash, equipment and health. A free shot
at an empty cell is potential denial, not evidence of seeing a rival.
Approximate plant polygons and lanes use map data alone. No actual
later positions or choice of destination enter the projections.

Where the C4 carrier at the kill is still alive, focus on nearer
site by current route. Else favor larger T approach mass. Postplant
use proximity to the recorded planter at the observed plant.
Last-known carrier/kit comes from the kill, not later pickups.

Primary: Contest against Pressure for T win at the first eligible
read of each round. Refit every control including Stand (zero recent
motion), Peer (teammate's movement), Back (negate displacement),
Elsewhere (opposite site), Spin (teammate aim), Dry (remove smoke
and flash), Paths (no shooting lanes) and Cover (lanes alone).
Retain the Iolite Pressure design and folds for every fit. Only
the added features change. After-clock deaths define retrospective
strata only. Paired series intervals condition on fixed forecasts.
After initial scores, probe why Elsewhere beat Contest. Refit
FarPaths, FarCover, FarPeer, FarStand, FarSpin and FarDry on that
site. Both pools both sides of the map by averaging blocks. Cross
concatenates them. Alternative is a separate strict first-read diagnostic:
forecast a later observed plant on the alternative site against no
plant or one at the focused site, using the same preplant first reads
for fitting and scoring. For the 20% alarm, report precision, alarm count and median lead in
seconds to a correct plant. No site at the clock is assumed to be intended.
Drop_map reports sensitivity of win gains without each arena. Forecast
panels overlap. Intervals do not include model selection uncertainty.
Development only, all spectator, no inferred intent or causal claims.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import sites
from iolitevalue16 import OUT, SPLIT, development, expit, fit, intercept, prepare, rotate, saved, stats
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def spread(points, ids, k):
    xyz = points[ids]
    assert len(ids) >= k
    i = np.linalg.norm(xyz - xyz.mean(0), axis=1).argmin()
    d = np.full(len(xyz), np.inf)
    take = []
    for _ in range(k):
        take.append(ids[i])
        d = np.minimum(d, np.linalg.norm(xyz - xyz[i], axis=1))
        i = d.argmax()
    return take


def make_targets(tree, adj, ids):
    away = dijkstra(adj.T, indices=ids, min_only=True)
    out = spread(tree.data, ids, 8)
    for lo, hi in [(80, 440), (440, 920)]:
        out += spread(tree.data, np.flatnonzero((away >= lo) & (away < hi)), 8)
    return np.array(out)


def probe(z, u, post):
    folder = Path.home() / ".awpy"
    meta = json.loads((folder / "maps/map-data.json").read_text())
    fr = z["frame"].iloc[u].reset_index(drop=True).assign(seconds=z["time"][u])
    bank = clouds(fr)
    n = len(u)
    row = np.arange(n)
    order = z["order"][u]
    pos = z["pos"][u, 2][row[:, None], order].copy()
    prev = z["pos"][u, 0][row[:, None], order].copy()
    xyz = pos[:, :, :3]
    live = pos[:, :, 5] > 0
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        lookup = {tuple(k): i for i, k in enumerate(f["kills"])}
        ids = np.array(
            [lookup[k] for k in zip(z["r"][u], z["tick"][u] - 32, z["initiator"][u], z["fallen"][u], strict=True)]
        )
        c4 = f["fields"][ids, :, 0] & live & ~post[:, None]
    with np.load(OUT / "fuseclock-local.npz") as f:
        index = {k: i for i, k in enumerate(f["r"])}
        bomb = np.zeros((n, 3))
        bomb[post] = f["bomb"][[index[k] for k in z["r"][u[post]]]]
    dims = (n, 10, 48)
    route = np.zeros(dims, "f")
    rays = np.zeros(dims, bool)
    smoke = np.zeros_like(rays)
    toward = np.zeros((*dims, 3), "f")
    focus = np.zeros(n, int)
    centers = np.zeros((n, 2, 8, 3), "f")
    for m, ix in fr.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        roots = list(sites(m, tree.data, meta["de_" + m]))
        target = np.concatenate([make_targets(tree, adj, ids) for ids in roots])
        cell = tree.data[target].astype("f")
        centers[ix] = cell.reshape(2, 24, 3)[:, :8]
        distance = dijkstra(adj.T, indices=target).T.astype("f")
        err, node = tree.query(xyz[ix])
        path = distance[node]
        direct = np.linalg.norm(cell - xyz[ix, :, None], axis=3)
        route[ix] = np.where((err[..., None] < 180) & np.isfinite(path), np.maximum(path, direct), direct)
        gap = route[ix].reshape(len(ix), 10, 2, 24)[..., :8].min(3)
        a = (np.exp(-gap / 800) * live[ix, :, None])[:, :5].sum(1)
        dest = np.where(c4[ix].any(1), (c4[ix, :, None] * gap).sum(1).argmin(1), a.argmax(1))
        seen = np.linalg.norm(bomb[ix, None] - cell, axis=2).reshape(len(ix), 2, 24)[:, :, :8].min(2)
        focus[ix] = np.where(post[ix], seen.argmin(1), dest)
        tri = np.fromfile(folder / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        eye = xyz[ix].copy()
        eye[:, :, 2] += 64 - 18 * pos[ix, :, 11]
        cell[:, 2] += 42
        vec = cell - eye[:, :, None]
        toward[ix] = vec / np.linalg.norm(vec, axis=3, keepdims=True).clip(1)
        x, y = np.where(live[ix])
        x = np.repeat(x, 48)
        y = np.repeat(y, 48)
        c = np.arange(len(x)) % 48
        orig = eye[x, y]
        end = cell[c]
        r = ix[x]
        lit = clear(scene, orig, end)
        rays[r, y, c] = lit
        smoke[r[lit], y[lit], c[lit]] = obscured(bank, r[lit], orig[lit], end[lit])
        del mesh, scene, tri
    assert np.isfinite(route).all()
    return pos, prev, live, c4, focus, route, rays, smoke, toward, centers


def features(data):
    now, prev, live, c4, focus, dist, lit, smoke, delta, _ = data
    n = len(now)
    row = np.arange(n)
    peer = rotate(live)
    step = now[:, :, :2] - prev[:, :, :2]
    step *= np.minimum(1.0, 125 / np.linalg.norm(step, axis=2, keepdims=True).clip(1.0))
    yaw, pitch = np.deg2rad(now[:, :, 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    value = (0.55 + 0.45 * np.sqrt(now[:, :, 5] / 100)) * (0.55 + 0.45 * (now[:, :, 7] / 4500).clip(0, 1.5))
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    blind = now[:, :, 14] > 0

    def summarize(a, site):
        # Average underlying directional gaps across cells and
        # retain extremes over the plant area to reflect open options.
        selected = a.reshape(n, 2, 24)[row, site]
        return np.c_[selected[:, :8].mean(1), selected[:, 8:].mean(1), selected[:, :8].max(1)]

    def pressure(move, gaze, site, dry=False):
        progress = (move[:, :, None] * delta[:, :, :, :2]).sum(-1)
        adjusted = np.maximum(0, dist - progress)
        # Distances to first and second players from each side.
        v = np.where(live[:, :, None], adjusted, 8000.0).reshape(n, 2, 5, 48)
        a, b = np.partition(v, 1, axis=2)[:, :, :2].transpose(2, 0, 1, 3)
        advantage = np.tanh((a[:, 1] - a[:, 0]) / 650)
        double = expit((a[:, 1] - b[:, 0]) / 280) - expit((a[:, 0] - b[:, 1]) / 280)

        def gap(x):
            return x[:, 0] - x[:, 1]

        influence = np.exp(-adjusted / 850) * value[:, :, None] * live[:, :, None]
        mass = gap(influence.reshape(n, 2, 5, 48).sum(2))
        cosine = (delta * gaze[:, :, None]).sum(-1)
        attack = lit if dry else lit & ~smoke
        awake = (0.35 + 0.65 * ready) * (1 if dry else 1 - 0.90 * blind)
        cover = attack * (0.35 + 0.65 * np.maximum(cosine, 0) ** 5) * awake[:, :, None] * value[:, :, None]
        line = cover.reshape(n, 2, 5, 48)
        denial = gap(line.max(2))
        support = gap(line.sum(2) - line.max(2))
        weak = gap(np.exp(-a / 500) * (1 - line[:, ::-1].max(2).clip(0, 1)))
        return np.column_stack([summarize(f, site) for f in (advantage, double, mass, denial, support, weak)])

    actual = pressure(step, face, focus)
    controls = dict(
        contest=actual,
        paths=actual[:, :9],
        cover=actual[:, 9:15],
        peer=pressure(step[row[:, None], peer], face, focus),
        back=pressure(-step, face, focus),
        stand=pressure(step * 0, face, focus),
        spin=pressure(step, face[row[:, None], peer], focus),
        elsewhere=pressure(step, face, 1 - focus),
        dry=pressure(step, face, focus, True),
    )
    far = controls["elsewhere"]
    controls.update(
        farpaths=far[:, :9],
        farcover=far[:, 9:15],
        both=0.5 * (actual + far),
        cross=np.c_[actual, far],
        farpeer=pressure(step[row[:, None], peer], face, 1 - focus),
        farstand=pressure(step * 0, face, 1 - focus),
        farspin=pressure(step, face[row[:, None], peer], 1 - focus),
        fardry=pressure(step, face, 1 - focus, True),
    )
    return controls


def run(z, d, u, s, prepared, blocks):
    reg, here, _, _, p, _ = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    out = {name: np.full(len(r), np.nan) for name in ["pressure", *blocks]}
    for train, test in zip(*z[s], strict=True):
        t, v = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[t]]))
        assert not legal[r[v]].any()
        raw = reg[legal]
        mu = raw.mean(0)
        sd = raw.std(0).clip(0.05)
        a = intercept(((raw - mu) / sd).clip(-5, 5))
        prior = intercept(((here - mu) / sd).clip(-5, 5)) @ fit(a, y[legal], 100)
        X = intercept(((base - base[t].mean(0)) / base[t].std(0).clip(0.05)).clip(-5, 5))
        out["pressure"][v] = expit(prior[v] + X[v] @ fit(X[t], target[t], 300, prior[t]))
        for name, block in blocks.items():
            m = block[t].mean(0)
            a = ((block - m) / block[t].std(0).clip(0.05)).clip(-5, 5)
            f = np.c_[X[t], a[t]]
            out[name][v] = expit(prior[v] + np.c_[X[v], a[v]] @ fit(f, target[t], 300, prior[t]))
    assert np.isfinite(list(out.values())).all()
    return out


def alternative(z, d, u, prepared, data, blocks, rows):
    # Outcomes computed separately. Later plants never enter the forecast matrix.
    r = z["r"][u]
    tick = z["tick"][u]
    _, _, _, _, p, post = prepared
    eligible = p["first"] & ~post
    with np.load(OUT / "fuseclock-local.npz") as f:
        times = np.full(len(d), np.inf)
        times[f["r"]] = f["tick"]
        where = np.zeros((len(d), 3))
        where[f["r"]] = f["bomb"]
    planted = np.isfinite(times[r]) & (times[r] > tick)
    sites = np.linalg.norm(where[r, None, None] - data[-1], axis=3).min(2).argmin(1)
    label = (planted & (sites != data[4])).astype(float)
    x = np.c_[p["material"], p["access"], p["aim"][:, :7]]
    out = {}
    for train, test in zip(*z["strict"], strict=True):
        t = train[u] & eligible
        v = test[u] & eligible
        if not v.any():
            continue
        for name in ["pressure", "contest", "elsewhere", "farpeer", "farstand", "farspin", "farpaths", "cross"]:
            b = x if name == "pressure" else np.c_[x, blocks[name]]
            q = intercept(((b - b[t].mean(0)) / b[t].std(0).clip(0.05)).clip(-5, 5))
            out.setdefault(name, np.full(len(r), np.nan))[v] = expit(q[v] @ fit(q[t], label[t], 80))
    for name, ref in [("elsewhere", k) for k in out if k != "elsewhere"] + [("cross", "pressure")]:
        report(rows, "strict", "alternative", eligible, name, ref, out, label, d.iloc[r])
    for name in ["pressure", "cross"]:
        alarm = eligible & (out[name] >= 0.20)
        success = alarm & (label > 0)
        lead = (times[r] - tick)[success] / 64
        print(name, "alarms and successes", alarm.sum(), success.sum(), np.median(lead), flush=True)
        rows.append(
            dict(
                split="strict",
                scope="alarm20",
                model=name,
                ref="alternate_plant",
                n=alarm.sum(),
                hits=success.sum(),
                observed=label[alarm].mean(),
                forecast=out[name][alarm].mean(),
                lead_seconds=np.median(lead),
            )
        )
        if name == "cross":
            best = np.argmax(np.where(success, out[name], -1))
            print(
                "alarm",
                d.iloc[r[best]][["series", "demo", "round"]].to_dict(),
                tick[best],
                times[r[best]] - tick[best],
                data[4][best],
                sites[best],
                out["pressure"][best],
                out["cross"][best],
                flush=True,
            )
    print("alternative", int(label[eligible].sum()), int(eligible.sum()), flush=True)
    return label, sites, times[r] - tick


def report(rows, s, scope, mask, name, ref, p, y, fr):
    a = p[name][mask]
    b = p[ref][mask]
    truth = y[mask]
    loss = (a - truth) ** 2
    base = (b - truth) ** 2
    assert np.isfinite(loss + base).all()
    rows.append(
        dict(
            split=s,
            scope=scope,
            model=name,
            ref=ref,
            n=mask.sum(),
            score=loss.mean(),
            base=base.mean(),
            gain=(base - loss).mean(),
            forecast=a.mean(),
            observed=truth.mean(),
            **stats(fr[mask], base - loss),
        )
    )


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    data = probe(z, u, post)
    blocks = features(data)
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
        pre=~post,
        planted=post,
    )
    rows = []
    other, sites, delay = alternative(z, d, u, prepared, data, blocks, rows)
    for s in SPLIT:
        p = run(z, d, u, s, prepared, blocks)
        print(s, {k: round(float(((a[first] - y[first]) ** 2).mean()), 7) for k, a in p.items()}, flush=True)
        for scope, mask in groups.items():
            if s != "strict" and scope not in ("first", "all", "clear32"):
                continue
            tests = [
                ("contest", "pressure"),
                ("elsewhere", "pressure"),
                ("elsewhere", "contest"),
                ("cross", "pressure"),
                ("both", "pressure"),
            ]
            if scope in ("first", "all"):
                tests.extend([("contest", k) for k in ("paths", "cover", "peer", "back", "stand", "spin", "dry")])
                tests.extend(
                    [("elsewhere", k) for k in ("farpaths", "farcover", "farpeer", "farstand", "farspin", "fardry")]
                )
                tests.extend([(k, "pressure") for k in ("paths", "cover", "farpaths", "farcover")])
            for name, ref in tests:
                report(rows, s, scope, mask, name, ref, p, y, fr)
        if s == "strict":
            for arena in sorted(fr["map"].unique()):
                report(
                    rows, s, "drop_" + arena, first & (fr["map"].to_numpy() != arena), "elsewhere", "pressure", p, y, fr
                )
            for flag, name in [
                (other > 0, "other_plant"),
                ((other == 0) & np.isfinite(delay), "near_plant"),
                (~np.isfinite(delay), "unplanted"),
            ]:
                report(rows, s, name, first & ~post & flag, "elsewhere", "pressure", p, y, fr)

            assert abs(((y[first] - p["pressure"][first]) ** 2).mean() - 0.18187693) < 1.0e-8
            for k in ["contest", "elsewhere"]:
                i = np.argmax(np.where(first & ~post & (lag > 32) & (other > 0), abs(p[k] - p["pressure"]), -1))
                print("plant ticks and site", delay[i], sites[i])
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    data[4][i],
                    data[0][i, :, 5],
                    np.round(blocks[k][i], 3),
                    {j: round(float(a[i]), 3) for j, a in p.items()},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "sugilitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

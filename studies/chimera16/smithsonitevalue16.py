"""Smithsonite. Can defenders reach a denial angle before a plant?

Development only. All 13,169 preplant readings two seconds after an
Aragonite wound. Primary strict T win test compares the staged Contest
with Phosgenite's Named at fixed first opposing gun kill and trade
probabilities. Strict excludes both teams, event and map. Teams keeps
the first two exclusions. Maps excludes just the map. First is the
first eligible reading per round in the specified scope. Clocks overlap.
Series intervals resample fixed forecasts. Secondary contrasts,
thresholds and refinements after the primary test are exploratory.

Each radar footprint has a static set of potential denial positions
where a standing eye has an unobstructed line within 1,350 units to
at least a quarter of sampled crouched plant locations. Measure the
shortest directed walk to those positions or into the footprint.
When more than 180 units from the nearest navigation node or when no
path is available, use straight-line distance. For current poses only,
estimate coverage through static geometry and a smoke mask. Sample
candidate plant spots by farthest-point spacing, without any match
history or actual plant positions. All opponent information belongs
to spectator review. Actual choices, player knowledge and causal
effects of rotating are unknown.

Contest compares time for the carrier to reach either site against
time for each player to reach a potential firing line. Estimate time
from distance after one half-second projection at recent velocity,
then 210 units/s. A soft margin allows defenders and escorts to arrive
by the middle of the plant. Summarize local force, lack of early and
late coverage, escort pressure, angular spread and late reinforcement.
Use soft site weights from T access and the carrier. Direct omits the
kill and trade branch on identical inputs. Power is the corresponding
direct comparison for Named. All variants keep the original Named
features. Controls alter only Contest inputs. Static, Back and Shift
remove, reverse and reassign route progress. Mirror exchanges CT sites.
Shuffle rotates access among living CTs. Moved rotates the carrier
status among living Ts. Footprint dispenses with all firing-line
probes. No_ray removes current probes. Fixed uses a four-second
approach regardless of C4 distance or timer.

Territory compares expected arrival over spatially thinned map nodes
by routes and present strength. Summarize proximity, nearest player
and relative support near each site and across the map. Wide combines
Territory with Contest. Immediate fits Wide without branching. Fast
uses a single territory feature. All added features get half weight
after training-only standardization, equivalent to stronger shrinkage.

Plant12 asks whether a plant will occur within twelve seconds. All
branch prices integrate the same 101 held possibilities, comprising
50 rival pairs, each traded or untraded, and a residual. For suffix
_plant in the round task, also integrate both plant outcomes within
each kill branch. Fit on the realized branch in training only. A plant
may occur before the end of the short exchange. These are joint
forecasts that allow either order of events.

Even means equal live counts. Blocked means no current unobstructed
rival line with the smoke proxy. Both requires both conditions. The
first_shift rows orient probabilities and observed rates toward the
side gaining confidence from Named to Wide at the first margin crossing.
Plant frequencies in those rows always refer to T. First_alert keeps
the first Wide crossing per eligible round for the 12-second plant.
Median and Five report lead in seconds and hits at least 5 s early.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import sites
from pairpaths16 import graph
from phosgenitevalue16 import (
    GPU,
    OUT,
    SLOT,
    assess,
    complete,
    cues,
    development,
    economy,
    expit,
    force,
    gap,
    gather,
    groups,
    intervention,
    load,
    logistic,
    match,
    rotate,
    side,
    standard,
)
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "smithsonitevalue.csv"


def norm(x):
    return np.linalg.norm(x, axis=-1)


def sample(pts):
    d = norm(pts - pts.mean(0))
    chosen = [d.argmin()]
    closest = norm(pts - pts[chosen[0]])
    for _ in range(11):
        i = closest.argmax()
        if closest[i] < 45:
            break
        chosen.append(i)
        closest = np.minimum(closest, norm(pts - pts[i]))
    return pts[chosen] + np.array([0, 0, 36])


def lines(scene, origin, target, smoke=None, rows=None):
    d = norm(target[None] - origin[:, None])
    ok = (d > 1) & (d <= 1350)
    i, j = np.where(ok)
    a, b = origin[i], target[j]
    ok[i, j] = clear(scene, a, b)
    if smoke is not None:
        ok[i, j] &= ~obscured(smoke, rows[i], a, b)
    return ok.mean(1)


def geometry(z, frame):
    frame = frame.reset_index(drop=True)
    frame["seconds"] = z["sec"]
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    scene_bank = clouds(frame)
    x = z["x"][:, 0]
    current = x[:, :, :3].copy()
    current[:, :, 2] += 64 - 18 * x[:, :, 11]
    poses = z["x"][:, [0, 2, 3], :, :3]
    result = np.zeros((len(frame), 3, 2, 10))
    cover = np.zeros((len(frame), 2, 10))
    direction = np.zeros((len(frame), 2, 10, 2))
    for name, ix in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        p = poses[ix]
        err, ids = tree.query(p)
        s, j = np.where(z["live"][ix])
        r = ix[s]
        for k, area in enumerate(sites(name, nodes, meta["de_" + name])):
            points = sample(nodes[area])
            eye = nodes + np.array([0, 0, 64])
            coverage = lines(scene, eye, points)
            roots = np.union1d(area, np.flatnonzero(coverage >= 0.25))
            steps = dijkstra(adj.T, indices=roots, min_only=True)[ids]
            straight = cKDTree(nodes[roots]).query(p)[0]
            path = np.where((err < 180) & np.isfinite(steps), np.maximum(steps, straight), straight)
            result[ix, :, k] = path
            cover[r, k, j] = lines(scene, current[r, j], points, scene_bank, r)
            vec = p[:, 0, :, :2] - points.mean(0)[:2]
            direction[ix, k] = vec / norm(vec)[:, :, None].clip(120)
        del mesh, scene, tri
    assert np.isfinite(result).all()
    return result, cover, direction


def race(z, body, danger, geo, key):
    route, cover, vec = geo
    live = z["live"]
    bag = z["kit"]
    n = len(live)
    held = (bag[:, :, 0] > 0) & live
    sec = 115 - z["sec"]
    # Current route to stand on the footprint and route to a firing line.
    dist = z["dist"][:, 0].astype(float)
    walk = (z["dist"][:, 1] - dist).clip(-115, 115)
    access = route[:, 0]
    gain = (route[:, 1] - access).clip(-115, 115)
    if key == "no_ray":
        cover = np.zeros_like(cover)
    if key == "static":
        walk *= 0
        gain *= 0
    if key == "back":
        walk *= -1
        gain *= -1
    if key == "lag":
        gain = (route[:, 2] - route[:, 1]).clip(-115, 115)
    if key == "footprint":
        access, gain, cover = dist, walk, np.zeros_like(cover)
    if key == "shift":
        peer = np.where(live, rotate(live), SLOT)

        def move(x):
            return np.take_along_axis(x, peer[:, None], 2)

        walk, gain = move(walk), move(gain)
    # Assumed speed for a rough clock. Cap extrapolation to one additional half second.
    travel = np.maximum(0, dist - walk) / 210
    line = np.maximum(0, access - gain) / 210
    if key in ("mirror", "shuffle"):
        peer = np.where(live, rotate(live), SLOT)

        def swap(x):
            y = x.copy()
            u = np.arange(n)[:, None, None]
            if key == "mirror":
                y[:, :, 5:] = x[:, ::-1, 5:]
            else:
                y[:, :, 5:] = x[u, np.arange(2)[None, :, None], peer[:, None, 5:]]
            return y

        travel, line, cover, vec = map(swap, (travel, line, cover, vec))
    if key == "moved":
        peer = rotate(live)
        held = held[np.arange(n)[:, None], peer] & live
    safe = body * (1 - 0.3 * danger)
    approach = np.exp(-travel / 4)
    carriers = (travel * held[:, None]).sum(2)
    tilt = (approach * (safe + 2 * held)[:, None])[:, :, :5].sum(2)
    p = expit(2 * gap(tilt))

    def weighted(x):
        return p * x[:, 0] + (1 - p) * x[:, 1]

    # If no current carrier is reported use a rough team arrival,
    # allowing time for retrieval. The late-clock controls are separate.
    nearest = np.where(live[:, None, :5], travel[:, :, :5], 50).min(2)
    eta = np.where(held.any(1)[:, None], carriers, nearest + 3)
    commit = expit((sec[:, None] - eta - 3.2) / 2) * np.exp(-eta / 10)
    if key == "fixed":
        eta = np.full_like(eta, 4.0)
        commit = np.ones_like(eta)
    delay = 2 * (bag[:, :, 12] <= 3) + 1.5 * (z["x"][:, 0, :, 14] > 0)
    guard = np.where(cover >= 0.25, 0, line) + 0.3 + 0.24 * delay[:, None]
    ready = expit((eta[:, :, None] + 1.5 - guard) / 1.3) * safe[:, None]
    early = expit((eta[:, :, None] - guard) / 1.3) * safe[:, None]
    attack = ready[:, :, :5]
    defend = ready[:, :, 5:]
    race = attack.sum(2) - defend.sum(2)
    vacancy = np.prod(1 - defend.clip(0, 1), axis=2)
    blind = np.prod(1 - early[:, :, 5:].clip(0, 1), axis=2)
    local = cover * safe[:, None]
    look = local[:, :, :5].sum(2) - local[:, :, 5:].sum(2)

    # Angular diversity around each potential plant location.
    def span(x, direction):
        return x.sum(2) - norm((x[..., None] * direction).sum(2))

    flank = span(attack, vec[:, :, :5]) - span(defend, vec[:, :, 5:])
    rearguard = defend.sum(2) - early[:, :, 5:].sum(2)
    escort = attack.sum(2) - (attack * held[:, None, :5]).sum(2)
    cols = [
        weighted(race * commit),
        weighted(vacancy * commit),
        weighted(look),
        weighted(escort * blind * commit),
        weighted(flank * commit),
        weighted(rearguard * commit),
    ]
    return np.column_stack(cols)


def territory(z, frame, body, danger):
    # First arrival at spatially thinned nav cells. Unsampled line-of-fire
    # obstacles alter movement only through the directed navigation graph.
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    x = z["x"][:, 0]
    out = np.zeros((len(frame), 2, 5))
    full = np.zeros((len(frame), 3))
    for name, ix in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data
        pick = np.unique(np.floor(nodes / [230, 230, 140]), axis=0, return_index=True)[1]
        paths = dijkstra(adj.T, indices=pick).T.astype("f")
        weights = []
        for area in sites(name, nodes, meta["de_" + name]):
            route = dijkstra(adj.T, indices=area, min_only=True)[pick]
            w = np.exp(-route / 740)
            weights.append(w / w.sum())
        basis = np.stack(weights).T
        for h in range(0, len(ix), 96):
            u = ix[h : h + 96]
            err, idx = tree.query(x[u, :, :3])
            route = paths[idx]
            direct = norm(x[u, :, None, :3] - nodes[pick])
            dist = np.where((err < 180)[:, :, None] & np.isfinite(route), np.maximum(route, direct), direct)
            # First opposing arrival and marginal backup at a given point.
            live = z["live"][u]
            safe = body[u] * (1 - 0.3 * danger[u])
            influence = np.exp(-dist / 900) * safe[:, :, None]
            race = np.where(live[:, :, None], dist + 260 * (1 - safe[:, :, None]), 20000)
            lead = race[:, 5:].min(1) - race[:, :5].min(1)
            control = expit(lead / 280)
            first = influence[:, :5].max(1) - influence[:, 5:].max(1)
            force = influence[:, :5].sum(1) - influence[:, 5:].sum(1)
            # Compare residual influence after removing each side's strongest contributor.
            backup = force - first
            lock = (lead > 0) * influence[:, :5].max(1) - (lead < 0) * influence[:, 5:].max(1)
            full[u] = np.stack([control.mean(1), first.mean(1), backup.mean(1)], 1)
            out[u] = np.stack([v @ basis for v in (control, first, force, backup, lock)], 2)
    assert np.isfinite(out).all()
    return out, full


def select(z, body, danger, areas):
    out, full = areas
    held = z["kit"][:, :, 0] > 0
    safe = body * (1 - 0.3 * danger)
    reach = np.exp(-z["dist"][:, 0] / 825)
    tilt = (reach[:, :, :5] * (safe[:, None, :5] + 2 * held[:, None, :5])).sum(2)
    p = expit(2 * gap(tilt))
    q = expit(2 * gap((reach[:, :, :5] * safe[:, None, :5]).sum(2)))

    def mix(pr):
        return pr[:, None] * out[:, 0] + (1 - pr[:, None]) * out[:, 1]

    return {
        "territory": np.c_[mix(p)[:, :3], full[:, 0]],
        "sweep": np.c_[out[:, :, 0].max(1), out[:, :, 0].min(1), full],
        "free": np.c_[mix(q)[:, :3], full[:, 0]],
        "hold": mix(p)[:, :1],
        "other": mix(1 - p)[:, :1],
        "global": full,
        "backup": mix(p)[:, [1, 3, 4]],
    }


def predict(z, cv, f, forms, effects, ev, extras=0.5):
    n = len(ev)
    pred = {}
    plant = {}
    dist = complete(f["direct_edges"])
    row = np.arange(n)
    near = z["plant"] <= 12 * 64
    y = z["win"]
    assert (z["plant"] > 0).all()
    for train, test in zip(*cv, strict=True):
        w = y[train]
        label = near[train]
        seen = effects[row[train], ev[train]]
        possible = effects[test]
        for k, data in forms.items():
            x = standard(data, train)
            x[:, 26:] *= extras
            features = x[train]
            plain = x[test]
            u = np.c_[features, seen]

            def staged(b, m=plain, grid=possible):
                return (m @ b[:-11])[:, None] + grid @ b[-11:]

            score = staged(logistic(u, w, penalty=125))
            outcome = (expit(score) * dist[test]).sum(1)
            pred.setdefault(k, np.zeros(n))[test] = outcome
            if k in ("contest", "named", "wide"):
                name = {"contest": "direct", "named": "power", "wide": "immediate"}[k]
                pred.setdefault(name, np.zeros(n))[test] = expit(plain @ logistic(features, w, penalty=125))
                plant.setdefault(name, np.zeros(n))[test] = expit(plain @ logistic(features, label, penalty=125))
            if k in ("contest", "named", "wide", "static", "mirror", "footprint", "fixed", "moved"):
                odds = expit(staged(logistic(u, label, penalty=125)))
                plant.setdefault(k, np.zeros(n))[test] = (odds * dist[test]).sum(1)
                if k in ("contest", "named", "wide"):
                    # Conditional price under both possible objective statuses.
                    beta = logistic(np.c_[u, 3 * label], w, penalty=125)
                    logit = staged(beta[:-1])
                    mixed = expit(logit + 3 * beta[-1]) * odds + expit(logit) * (1 - odds)
                    pred.setdefault(k + "_plant", np.zeros(n))[test] = (mixed * dist[test]).sum(1)
    for results in (pred, plant):
        assert all(np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in results.values())
    return pred, plant


def calls(z, frame, scope, mask, p, plant, rows):
    old = p["named"]
    new = p["wide"]
    y = z["win"]
    for cut in (0.025, 0.05, 0.10):
        shift = new - old
        ids = np.flatnonzero(mask & (abs(shift) >= cut))
        ix = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(ix):
            continue
        favor = shift[ix] > 0
        actual = y[ix] == favor
        q = np.where(favor, new[ix], 1 - new[ix])
        prior = np.where(favor, old[ix], 1 - old[ix])
        cost = (prior - actual) ** 2 - (q - actual) ** 2
        rows.append(
            dict(
                split="strict",
                scope="first_shift",
                task=scope,
                n=len(ix),
                model="wide",
                ref="named",
                cut=cut,
                eligible=len(np.unique(z["r"][mask])),
                observed=actual.mean(),
                forecast=q.mean(),
                prior=prior.mean(),
                hits=actual.sum(),
                miss=(~actual).sum(),
                gain=cost.mean(),
                prior_plant=plant["named"][ix].mean(),
                new_plant=plant["wide"][ix].mean(),
                actual_plant=(z["plant"][ix] <= 768).mean(),
            )
        )
        if cut == 0.05:
            for hit in [True, False]:
                use = ix[actual == hit]
                if len(use):
                    j = use[np.argmax(abs(shift[use]))]
                    a = frame.iloc[j]
                    print(
                        scope,
                        a.pair,
                        a["map"],
                        a["round"],
                        z["tick"][j],
                        "T prior/new",
                        old[j],
                        new[j],
                        "won",
                        y[j],
                        "C4",
                        np.flatnonzero(z["kit"][j, :, 0]),
                        "dist",
                        z["dist"][j, 0, :, z["live"][j]].round(0).tolist(),
                        "plant",
                        z["plant"][j] / 64,
                        "lag",
                        (z["lag"][j] / 64 if z["lag"][j] <= 128 else None),
                        flush=True,
                    )


def plant_calls(z, frame, mask, plant, rows, name):
    for cut in (0.5, 0.75):
        p = plant["wide"]
        ids = np.flatnonzero(mask & (p >= cut))
        ix = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(ix):
            continue
        hit = z["plant"][ix] <= 768
        t = z["plant"][ix][hit] / 64
        rows.append(
            dict(
                split="strict",
                scope="first_alert",
                task=name,
                model="wide",
                ref="named",
                cut=cut,
                n=len(ix),
                eligible=len(np.unique(z["r"][mask])),
                observed=hit.mean(),
                forecast=p[ix].mean(),
                prior=plant["named"][ix].mean(),
                hits=hit.sum(),
                miss=(~hit).sum(),
                median=np.median(t) if len(t) else None,
                five=(t >= 5).sum(),
                T_wins=z["win"][ix].sum(),
            )
        )
        if cut == 0.5 and name == "plant12_both":
            for result in (True, False):
                jj = ix[hit == result]
                if len(jj):
                    i = jj[np.argmax(p[jj] - plant["named"][jj])]
                    f = frame.iloc[i]
                    print(
                        "plant call",
                        f.pair,
                        f["map"],
                        f["round"],
                        z["tick"][i],
                        "old",
                        plant["named"][i],
                        "new",
                        p[i],
                        "plant",
                        z["plant"][i] / 64,
                        "T won",
                        z["win"][i],
                    )


def main():
    start = time.monotonic()
    z = load()
    d = development()[0]
    frame = d.iloc[z["r"]]
    body, danger = force(z, cues(z), "full")
    effects = intervention(z, body, danger)
    ev = match(z)
    base = np.column_stack(economy(z, body, danger))
    assert base.shape == (13169, 25)
    assert (z["plant"] > 0).all()
    geo = geometry(z, frame)
    print("geometry", round(time.monotonic() - start, 1), flush=True)
    forms = {"named": base}
    for key in ("contest", "static", "back", "mirror", "shuffle", "moved", "footprint", "shift", "fixed", "no_ray"):
        forms[key] = np.c_[base, race(z, body, danger, geo, key)]
    areas = territory(z, frame, body, danger)
    blocks = select(z, body, danger, areas)
    forms.update({name: np.c_[base, v] for name, v in blocks.items()})
    forms["wide"] = np.c_[forms["contest"], blocks["territory"]]
    forms["fast"] = np.c_[forms["contest"], blocks["hold"]]
    forms["no_flank"] = forms["contest"].copy()
    forms["no_flank"][:, -2] = 0
    forms["no_first"] = forms["contest"].copy()
    forms["no_first"][:, -6] = 0
    spare = ~z["seen"][:, 0].any((1, 2))
    even = gap(side(z["live"])) == 0
    both = spare & even
    rows = []
    print("constructed", round(time.monotonic() - start, 1), flush=True)
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(GPU, z, s)
        active = (
            forms
            if s == "strict"
            else {
                k: v
                for k, v in forms.items()
                if k
                in (
                    "named",
                    "contest",
                    "static",
                    "footprint",
                    "mirror",
                    "shuffle",
                    "fixed",
                    "moved",
                    "no_ray",
                    "territory",
                    "wide",
                )
            }
        )
        p, plant = predict(z, cv, f, active, effects, ev)
        if s == "strict":
            np.testing.assert_allclose(((p["named"] - z["win"]) ** 2).mean(), 0.1310158018, atol=1.0e-9, rtol=0)
            plant_calls(z, frame, even | ~even, plant, rows, "plant12_win")
            plant_calls(z, frame, both, plant, rows, "plant12_both")
            calls(z, frame, "win", even | ~even, p, plant, rows)
            calls(z, frame, "both", both, p, plant, rows)
        print(s, round(time.monotonic() - start, 1), flush=True)
        for key, mask in [("win", np.ones(len(ev), bool)), ("even", even), ("blocked", spare), ("both", both)]:
            for target, book, actual in [(key, p, z["win"]), ("plant12_" + key, plant, z["plant"] <= 768)]:
                if target.startswith("plant") and key in ("even", "blocked"):
                    continue
                use = (
                    book
                    if key == "win"
                    else {
                        a: b
                        for a, b in book.items()
                        if a
                        in (
                            "named",
                            "contest",
                            "static",
                            "mirror",
                            "shuffle",
                            "footprint",
                            "fixed",
                            "moved",
                            "no_ray",
                            "territory",
                            "wide",
                            "direct",
                            "immediate",
                            "wide_plant",
                        )
                    }
                )
                q = {k: v[mask] for k, v in use.items()}
                y = actual[mask]
                print(target, {k: round(float(((v - y) ** 2).mean()), 7) for k, v in q.items()}, flush=True)
                assess(rows, dict(r=z["r"][mask]), frame.iloc[mask], s, target, y, q, ["contest", "wide"])
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

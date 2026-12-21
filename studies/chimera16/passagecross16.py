"""Defenders covering the same approach, separate approaches or neither.

At each regular development preplant clock probe each T's shortest
directed nav route to both sites. Freeze opponents, smoke, stance,
flash, ammo and scopes. A clear sample is a geometric opportunity;
it does not reveal any actual future trajectory, attention or intent.

Compare a first defender, two defenders at any two points on the path,
two with rays to one sampled point and a pair separated by >=45 degrees
as seen horizontally from that point. Joint coverage also asks whether
the best two approaches are challenged by one or two different CTs.
All route choices, speed weights and carrier roles are fixed at cutoff.
Use the earlier breachlane plant model as a common reference.

Primary outcome: plant by 15 seconds. Access additionally counts a live
carrier within 600 route units at a sampled +5, +10 or +15 second clock.
Denial means a CT round end within 15 seconds without a preceding plant.
This last task also controls for current fighting and a closing clock.
Keep all preplant development clocks for these three targets. Positive
gain means a lower binary Brier score, refitting after excluding both
teams, event and map. Intervals resample held series and events at fixed
predictions. Folds overlap in training data. All results exploratory.

Swap the two sites or live T players in the added probe features.
Lag uses the defender's aim one second earlier, keeping current origins.
Dry ignores flashes and smoke only in the new probes. Scramble cyclically
shifts surviving CT identities separately for each T without changing any
individual T's exposure, number of holders or angular geometry.

Probe audit uses each T's nearer eligible site, route 300..1650, with
no current bilateral geometric ray. Incoming requires >half the capped
velocity component toward the 550-unit waypoint. Early means at least
one guard on the first two probes. Count damage by any means within 5s.
Hit_at_common counts cases where both defenders with a common projected
point damaged that T; the actual damage need not be there. Compare the
strongest common pair or, separately, the strongest common wide pair
to the nearest two or two ranked by one-second clipped motion and aim.
For these calls gain is additional correct calls per opportunity.
Both_in_view requires simultaneous potential sight on a half-second
sample from +1 to +5s and is scored only where these samples exist.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from breachlane16 import objective
from commitjoint16 import data
from commitstrict16 import compare
from edgepath16 import aim
from exactbridge16 import partners
from gapradar16 import sites
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

ROOT = Path.home() / ".awpy"
CACHE = OUT / "passagecross-local.npz"
LIMITS = np.array([300, 550, 850, 1250, 1650])
LEFT, RIGHT = np.triu_indices(5, k=1)


def destinations(d, pos, g, t):
    r = g["r"]
    nav = np.load(OUT / "pressgrid-local.npz")["nav"][r, :, -1, :5]
    meta = json.loads((ROOT / "maps/map-data.json").read_text())
    xyz = pos[:, :5, :3]
    coords = np.broadcast_to(xyz[:, None, :, None], (len(r), 2, 5, len(LIMITS), 3)).copy()
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(ROOT / "navs" / f"de_{m}.json")
        error, node = tree.query(xyz[ix])
        for s, src in enumerate(sites(m, tree.data, meta["de_" + m])):
            dist, nxt, _ = dijkstra(adj.T, indices=src, min_only=True, return_predecessors=True)
            valid = (error < 180) & np.isfinite(dist[node]) & g["live"][ix, :5]
            np.testing.assert_array_equal(valid, nav[ix, s])
            row, member = np.where(valid)
            start = node[row, member]
            at = start.copy()
            cost = error[row, member].copy()
            for u, limit in enumerate(LIMITS):
                for _ in range(len(tree.data)):
                    go = nxt[at]
                    step = dist[at] - dist[go.clip(min=0)]
                    ok = (go >= 0) & (cost + step <= limit)
                    if not ok.any():
                        break
                    cost[ok] += step[ok]
                    at[ok] = go[ok]
                else:
                    raise RuntimeError("cycle in map navigation")
                moved = at != start
                coords[ix[row[moved]], s, member[moved], u] = tree.data[at[moved]]
    order = np.c_[t["site"], 1 - t["site"]]
    coords = coords[np.arange(len(r))[:, None], order]
    offset = np.linalg.norm(coords - xyz[:, None, :, None], axis=-1)
    assert (offset <= LIMITS + 0.01).all()
    np.testing.assert_allclose(offset[..., 1], g["norm"][:, :, :5], atol=1e-4)
    return coords


def generate(d, h, g, t):
    r = g["r"]
    pos = h[r, -1]
    prior = h[r, -3]
    xyz = destinations(d, pos, g, t)
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = (hand[..., 0] >= 4) & (hand[..., 1] > 0) & (hand[..., 2] == 0) & g["live"]
    blind = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[r, -1, :, 2] > 0
    bank = clouds(d)[r]
    eye = pos[..., :3].copy()
    eye[..., 2] += 64 - 18 * pos[..., 11]
    shape = (len(r), 2, 5, 5, len(LIMITS))
    pack = {
        q: np.zeros(shape, dtype=bool if q in ("wall", "smoke", "gate") else "f")
        for q in ("wall", "smoke", "gate", "near", "now", "old")
    }
    for m, k in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(ROOT / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for a in range(0, len(k), 300):
            ids = k[a : a + 300]
            n, i, j = np.where(g["live"][ids, :5, None] & g["live"][ids, None, 5:])
            q = ids[n]
            src = eye[q, j + 5]
            base = xyz[q, :, i].reshape(len(i), -1, 3)
            high = base.copy()
            high[..., 2] += 64 - 18 * pos[q, i, 11, None]
            body = base.copy()
            body[..., 2] += 45 - 14 * pos[q, i, 11, None]
            count = body.shape[1]
            start = np.repeat(src, count, axis=0)
            end = body.reshape(-1, 3)
            wall = clear(scene, start, end) | clear(scene, start, high.reshape(-1, 3))
            u = np.flatnonzero(wall)
            veil = np.zeros(len(wall), bool)
            veil[u] = obscured(bank, q[u // count], start[u], end[u])
            now, gate, near = aim(src, body, pos[q, j + 5], scope[q, j + 5])
            old = aim(src, body, prior[q, j + 5], scope[q, j + 5])[0]
            for key, v in dict(wall=wall, smoke=veil, near=near, now=now, gate=gate, old=old).items():
                pack[key][q, :, i, j] = v.reshape(len(q), 2, len(LIMITS))
        print(m, len(k), flush=True)
        del mesh, scene, tri
    # Check the short route against an independently aggregated pipeline.
    guarded = pack["wall"] & ~pack["smoke"] & pack["gate"] & (ready & ~blind)[:, None, None, 5:, None]
    with np.load(OUT / "breachlane-local.npz") as c:
        np.testing.assert_array_equal(c["r"], r)
        np.testing.assert_array_equal(c["x"][:, :, :5, 6], guarded[..., :2].any((3, 4)))
        np.testing.assert_array_equal(c["x"][:, :, :5, 8], guarded[..., :2].any(4).sum(3) >= 2)
    np.savez_compressed(
        CACHE, r=r, limits=LIMITS, ready=ready[:, 5:], blind=blind[:, 5:], eye=eye[:, 5:], xyz=xyz, **pack
    )


def load(d, h, g, t):
    if not CACHE.exists():
        generate(d, h, g, t)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        np.testing.assert_array_equal(f["limits"], LIMITS)
        return dict(f)


def angles(z):
    # [row,site,T,pair,waypoint], computed without future poses.
    out = np.zeros((len(z["r"]), 2, 5, len(LEFT), len(LIMITS)), bool)
    for a in range(0, len(out), 1400):
        k = slice(a, a + 1400)
        v = z["eye"][k, None, None, :, None, :2] - z["xyz"][k, :, :, None, :, :2]
        v /= np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-6)
        out[k] = (v[:, :, :, LEFT] * v[:, :, :, RIGHT]).sum(-1) <= np.cos(np.pi / 4)
    return out


def quality(z, mode="now"):
    # Soft exposure still requires a loaded gun and being in the view
    # cone. Late route points are discounted for travel uncertainty.
    ready = z["ready"]
    line = z["wall"].copy()
    if mode != "dry":
        ready = ready & ~z["blind"]
        line &= ~z["smoke"]
    face = z["old" if mode == "lag" else "now"]
    gate = line & ready[:, None, None, :, None] & (face > 0)
    value = (0.3 + 0.7 * face) * (0.45 + 0.55 * z["near"])
    decay = np.array([1, 0.96, 0.9, 0.8, 0.7], dtype="f")
    return gate * value * decay


def overlap(g, threat):
    # For every pair of distinct T players compute the strongest
    # common defender and best two distinct defenders. For distinct
    # assignments only top two scores per player are needed.
    shared = np.minimum(threat[:, :, LEFT], threat[:, :, RIGHT]).max(-1)
    rank = np.sort(threat, axis=-1)
    best = rank[..., -1]
    spare = rank[..., -2]
    ct = threat.argmax(-1)
    same = ct[:, :, LEFT] == ct[:, :, RIGHT]
    first = np.minimum(best[:, :, LEFT], best[:, :, RIGHT])
    disjoint = np.maximum(
        np.minimum(best[:, :, LEFT], spare[:, :, RIGHT]), np.minimum(spare[:, :, LEFT], best[:, :, RIGHT])
    )
    distinct = np.where(same, disjoint, first)
    c = g["carrier"][:, :5]
    bomb = c[:, LEFT] | c[:, RIGHT]
    return np.c_[
        shared.max((1, 2)),
        distinct.max((1, 2)),
        (shared * bomb[:, None]).max((1, 2)),
        (distinct * bomb[:, None]).max((1, 2)),
    ]


def roster(g, edge, wide, mode):
    # Threat to each actor, at both sites. Preserve correct T proximity
    # and possession in the peer and wrong-site controls.
    if mode == "peer":
        index = g["peer"][:, :5]
        edge = np.take_along_axis(edge, index[:, None, :, None, None], axis=2)
        wide = np.take_along_axis(wide, index[:, None, :, None, None], axis=2)
    if mode == "other":
        edge = edge[:, ::-1]
        wide = wide[:, ::-1]
    # Complementarity at one waypoint vs two arbitrary route samples.
    pair = np.minimum(edge[:, :, :, LEFT], edge[:, :, :, RIGHT])
    common = pair.max((3, 4))
    apart = (pair * wide).max((3, 4))
    peak = edge.max(4)
    ordered = np.sort(peak, axis=-1)
    first = ordered[..., -1]
    second = ordered[..., -2]
    np.testing.assert_array_less(common, second + 1e-5)
    move = g["step"][:, :, -1, :5]
    speed = g["align"][:, :, :5, 3]
    close = np.exp(-g["route"][:, :, :5] / 1500) * g["live"][:, None, :5]
    strength = close * (0.8 + 0.25 * move + 0.2 * speed)
    c = g["carrier"][:, None, :5]

    def summary(risk):
        return np.c_[(risk * strength).sum(2), (risk * c).max((1, 2))]

    one = np.c_[summary(first), summary(edge[..., :2].max((3, 4)))]
    anytwo = summary(second)
    cross = np.c_[summary(common), summary(apart)]
    links = strength[..., None] * peak
    team = overlap(g, links)
    return one, anytwo, cross, team, links


def scramble(g, links):
    # Independently permute live CT names per T. This leaves every
    # per-T risk and crossfire descriptor unchanged.
    n = len(links)
    p = g["peer"][:, 5:] - 5
    z = np.broadcast_to(np.arange(5), (n, 5)).copy()
    labels = []
    for _ in range(5):
        labels.append(z)
        z = np.take_along_axis(z, p, axis=1)
    ids = np.stack(labels, axis=1)
    shuffled = np.take_along_axis(links, ids[:, None], axis=3)
    shuffled *= g["live"][:, None, None, 5:]
    np.testing.assert_array_equal(np.sort(shuffled, axis=3), np.sort(links, axis=3))
    return overlap(g, shuffled)


def design(g, t, z):
    with np.load(OUT / "breachlane-local.npz") as f:
        np.testing.assert_array_equal(g["r"], f["r"])
        _, baselines, label, masks = objective(g, t, dict(f))
    base = baselines["full"]
    wide = angles(z)
    edge = quality(z)
    one, two, cross, team, links = roster(g, edge, wide, "now")
    X = dict(
        base=base,
        single=np.c_[base, one],
        two=np.c_[base, one, two],
        angles=np.c_[base, one, two, cross],
        scramble=np.c_[base, one, two, cross, scramble(g, links)],
        full=np.c_[base, one, two, cross, team],
    )
    for key in ("other", "peer", "lag", "dry"):
        quality0 = quality(z, key) if key in ("lag", "dry") else edge
        terms = roster(g, quality0, wide, key)
        X[key] = np.column_stack([base, *terms[:4]])
    return X, label, masks, wide


def outcomes(d, g, label):
    r = g["r"]
    with np.load(OUT / "passagegrid-local.npz") as p:
        np.testing.assert_array_equal(r, p["r"])
        y = p["y15"]
        end = p["end"]
    plant = label["plant15"]
    np.testing.assert_array_equal(plant, np.isin(y, [1, 2]))
    # Current fighting, roster, remaining time. The future clock is a
    # label-only lookup. Absent sample and no earlier approach is false.
    closing = end[:, [0, 1, 2, 3, 4, 5, 6, 17, 18, 23, 24, 25, 26]]
    keys = ["series", "demo", "round", "seconds"]
    index = pd.MultiIndex.from_frame(d[keys])
    with np.load(OUT / "pressgrid-local.npz") as p:
        c = p["carrier"] & p["live"]
        near = ((p["dist"][:, :, -1, :, 0] <= 600) & c[:, None]).any((1, 2))
    access = plant.copy()
    for seconds in [5, 10, 15]:
        frame = d.iloc[r][keys].copy()
        frame["seconds"] += seconds
        target = index.get_indexer(pd.MultiIndex.from_frame(frame))
        access |= (target >= 0) & near[target.clip(min=0)]
    return access, y == 3, closing


def audit(rows, d, g, t, z, wide):
    # Use the nearer eligible site once per T. Restrict to no current
    # bilateral clear ray. Never require observed future arrival.
    path = g["route"][:, :, :5]
    valid = (path >= 300) & (path <= 1650) & g["live"][:, None, :5]
    i, j = np.where(valid.any(1))
    s = np.where(valid, path, np.inf).argmin(1)[i, j]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        state = f["state"][i[:, None], 5 * (5 + np.arange(5)) + j[:, None]]
    keep = state[..., 13:15].max((1, 2)) == 0
    i, s, j = i[keep], s[keep], j[keep]
    assert len(np.unique(i * 10 + j)) == len(i)
    r = g["r"][i]
    k = i, s, j
    raw = quality(z)[k]
    ready = raw > 0
    common = ready[:, LEFT] & ready[:, RIGHT]
    angle = wide[k] & common
    any_pair = common.any((1, 2))
    spread = angle.any((1, 2))
    danger = ready.any(2)
    num = danger.sum(1)
    with np.load(OUT / "outcomes-local.npz") as y:
        death = y["when"][r, j] > 0
        damage = y["damage"][r, 5:, j] > 0
    advance = np.stack([t["aim"], t["off"]], 1)[k]
    actual = damage[:, LEFT] & damage[:, RIGHT]
    early = ready[..., :2].any((1, 2))
    forward = g["align"][i, s, j, 3] > 0.5
    # Count distinct players damaging this T within five seconds.
    comparisons = dict(
        none=num == 0,
        single=num == 1,
        separate_points=(num >= 2) & ~any_pair,
        common_narrow=any_pair & ~spread,
        common_wide=spread,
        all_pairs=num >= 2,
    )
    for scope, mask in dict(hidden=num >= 0, incoming=forward, early=early).items():
        for ref, group in comparisons.items():
            q = mask & group
            if not q.any():
                continue
            rows.append(
                dict(
                    task="probe_audit",
                    scope=scope,
                    ref=ref,
                    n=q.sum(),
                    positive=death[q].sum(),
                    obs=death[q].mean(),
                    advance=advance[q].mean(),
                    hits=damage[q].any(1).mean(),
                    hit_from_guard=(damage[q] & danger[q]).any(1).mean(),
                    two_sources=actual[q].any(1).sum(),
                    two_from_guards=((damage[q] & danger[q]).sum(1) >= 2).sum(),
                    hit_at_common=(actual[q] & common[q].any(2)).any(1).sum(),
                    near_ray=early[q].mean(),
                )
            )
    # Name the two CTs with the strongest weaker member at a common
    # point. Keep the predicted names fixed for every outcome measure.
    near = state[keep, :, 0]
    with np.load(OUT / "triggerpath-local.npz") as path:
        np.testing.assert_array_equal(path["r"], g["r"])
        x = path["x"][i[:, None], 5 * j[:, None] + np.arange(5)]
    velocity = x[..., 4] + 0.25 * x[..., 2] + 0.10 * near
    linked = t["after"][i] >= 0
    b = t["after"][i].clip(min=0)
    with np.load(OUT / "pastview-local.npz") as z0:
        look = z0["possible"][b, :, 5:, j] & linked[:, None, None]
    assert look.shape == (len(j), 9, 5)
    pairs = np.minimum(raw[:, LEFT], raw[:, RIGHT])
    for scope, values in dict(common=pairs, wide=pairs * angle).items():
        rank = values.max(2)
        use = rank.max(1) > 0
        chosen = rank.argmax(1)
        a = np.c_[LEFT[chosen], RIGHT[chosen]]

        def events(ids):
            contacts = np.take_along_axis(damage, ids, axis=1)
            sight = np.take_along_axis(look, ids[:, None], axis=2)
            return dict(any_damage=contacts.any(1), both_damage=contacts.all(1), both_in_view=sight.all(2).any(1))

        observed = events(a)
        for ref, strength in dict(nearest=near, velocity=velocity).items():
            other = np.argsort(-strength, axis=1, kind="stable")[:, :2]
            assert (np.take_along_axis(near, other, axis=1)[use] > 0).all()
            alt = events(other)
            for key, truth in observed.items():
                mask = use & linked if key == "both_in_view" else use
                w = np.full(mask.sum(), 1 / mask.sum())
                gain = truth[mask].astype(float) - alt[key][mask]
                rows.append(
                    dict(
                        task=key,
                        scope=scope,
                        ref=ref,
                        n=mask.sum(),
                        positive=truth[mask].sum(),
                        obs=truth[mask].mean(),
                        control=alt[key][mask].mean(),
                        gain=gain.mean(),
                        **compare(d.iloc[r[mask]], gain, w),
                    )
                )


def score(rows, d, r, task, labels, X, masks, groups):
    seen = np.zeros(len(r), int)
    pred = {k: np.zeros(len(r)) for k in X}
    for tr, te in groups:
        seen[te] += 1
        for k, v in X.items():
            fit = LogisticRegression(solver="newton-cholesky", C=0.1, tol=2e-6, max_iter=50)
            fit.fit(v[tr], labels[tr])
            assert fit.n_iter_.max() < 50
            pred[k][te] = fit.predict_proba(v[te])[:, 1]
    assert (seen == 1).all()
    for scope, test in masks.items():
        w = np.full(test.sum(), 1 / test.sum())
        p = pred["full"][test]
        y = labels[test]
        for ref, v in pred.items():
            if ref == "full" or (scope != "all" and ref not in ("base", "single")):
                continue
            q = v[test]
            before = (y - q) ** 2
            after = (y - p) ** 2
            delta = before - after
            rows.append(
                dict(
                    task=task,
                    scope=scope,
                    ref=ref,
                    n=len(y),
                    positive=y.sum(),
                    obs=y.mean(),
                    predicted=p.mean(),
                    before=before.mean(),
                    brier=after.mean(),
                    gain=delta.mean(),
                    **compare(d.iloc[r[test]], delta, w),
                )
            )
    print(task, len(r), labels.sum(), np.mean((labels - pred["full"]) ** 2), flush=True)


def main():
    d, h, *_ = development()
    g, t = data()
    z = load(d, h, g, t)
    n = len(load_forecasts()[0])
    X, label, masks, wide = design(g, t, z)
    groups = list(partners(d, g["r"], n, "both", True))
    rows = []
    access, deny, closing = outcomes(d, g, label)
    for name, y in dict(plant15=label["plant15"], access15=access, denial15=deny).items():
        if name == "plant15":
            spec = X
        else:
            spec = {
                key: np.c_[v, closing] if name == "denial15" else v
                for key, v in X.items()
                if key in ("base", "single", "two", "scramble", "full", "other", "peer")
            }
        score(rows, d, g["r"], name, y, spec, masks, groups)
    audit(rows, d, g, t, z, wide)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passagecross.csv", index=False, float_format="%.10g")
    print(df.query("scope=='all'")[["task", "ref", "before", "brier", "gain"]].round(7).to_string(index=False))


if __name__ == "__main__":
    main()

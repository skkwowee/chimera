"""Gentian. Does the race to a dropped C4 change preplant kill prices?

Prespecified primary. Strict development T-win Brier on ongoing preplant
opposing gun kills, comparing Race with Dahlia Access. Change only when
the C4 is not held by a living T, a prior release can be located and no
intervening pickup was recorded through the clock. Fit a regularized
logit update on these training events alone, offset by in-sample Access.
Reproduce Access from legal training rounds on each fold, never use held
forecasts in training. Paired series intervals do not include uncertainty
from training or successive development checks. First selects the first
eligible preplant kill in the round, ties by input order.

Release location is an estimate, not observed object coordinates or
evidence that any player knew the location. Use the dropper's position
when releasing the C4, also during freeze if available, and test the
deadline for a recovery followed by a plant. No future evidence enters
features. Pickup in the next 5 seconds before round end is a secondary
label. Each release can correspond to many later kill clocks.

Age separates freeze and death releases. Race adds the timing of the
nearest T and CT to that release, the shortest directed route to a radar
site afterwards, time left for planting, CT arrival to either site and
the teams' health, heading, movement and coverage of the release point.
Approximate coverage with a torso ray, current static geometry and smoke
and a ready facing shooter. No assertion about intent or perception.
Straight substitutes direct distances for the two recovery legs only.
Still removes approach and facing aggregates, Blind removes ray terms.
Mirror refits on the release reflected through the live player centroid.
Flip evaluates that wrong point with the Race parameters. Initial uses
one first located release clock per round. Late begins at 90 seconds,
Fresh requires a current drop, Placed means no coincident dropper death.

Secondary pathway. Price an eventual plant versus no plant, with T-win
probabilities for each learned using an Access logit offset. Train all
three heads in the same outer fold. Price is their expectation. Hard
suppresses the plant branch with less than 3.2 seconds and C4 not drawn.
No observed future plant or terminal status enters the held prediction.
Combined averages Race and Hard. The branches use lower-dimensional
summaries of current economy, objective, zone, player and site pressure
plus Race for any located drop. The clock is an approximate 115 seconds
after freeze ends. A currently drawn C4 does not prove a plant attempt.

Exploratory Reach added after seeing high pickup calibration errors. It
adds fastest straight and directed T travel margins under 245 units per
second, course and height to Straight. This is a soft opportunity bound,
not guaranteed reachability. Pickup labels are demo reports only. Count
reported drops that conflict with current inventory separately and keep
inventory as the authority for those clocks.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from dahliavalue16 import (
    CACHE,
    ITEM,
    OUT,
    DemoParser,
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
    sources,
)
from gapradar16 import sites
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit

FILE = OUT / "gentianvalue-events-local.npz"


def extract(z):
    frame = z["frame"]
    files = {key: path for path, key in sources()}
    record = np.zeros((len(frame), 8))
    wait = np.full(len(frame), 99999)
    for m, ((s, a), ids) in enumerate(frame.groupby(["series", "demo"]).indices.items()):
        path = OUT / f"gentianvalue-{m}-local.npz"
        if path.exists():
            with np.load(path) as bank:
                np.testing.assert_array_equal(z["kills"][ids], bank["kills"])
                record[ids] = bank["record"]
                wait[ids] = bank["wait"]
            continue
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{a}.npz")["rounds"]
        parser = DemoParser(str(files[f"{s}/{a}"]))
        ev = dict(
            parser.parse_events(
                ["bomb_pickup", "bomb_dropped", "player_spawn", "player_death"], player=["team_num", "X", "Y", "Z"]
            )
        )
        dr = ev["bomb_dropped"].sort_values("tick")
        dr = dr[dr.user_team_num == 2]
        pk = ev["bomb_pickup"].tick.to_numpy()
        spawn = ev["player_spawn"]
        spawn = spawn[(spawn.user_team_num == 2) & spawn.user_steamid.notna()].sort_values("tick")
        deaths = ev["player_death"]
        for start in np.unique(z["start"][ids]):
            actors = spawn[spawn.tick <= start].drop_duplicates("user_steamid", keep="last").tail(5)
            lower = actors.tick.min() if len(actors) == 5 else start
            lower = max(lower, bounds[bounds[:, 1] < start, 1].max(initial=-1) + 1, start - 64 * 32)
            for i in ids[z["start"][ids] == start]:
                now = z["tick"][i]
                tmp = dr[(dr.tick >= lower) & (dr.tick <= now)]
                if tmp.empty:
                    continue
                b = tmp.iloc[-1]
                t = int(b.tick)
                if (tmp.tick == t).sum() > 1 or ((pk >= t) & (pk <= now)).any():
                    continue
                died = ((deaths.tick == t) & (deaths.user_steamid == b.user_steamid)).any()
                record[i] = [1, t, (now - t) / 64, died, t < start, b.user_X, b.user_Y, b.user_Z]
                future = pk[(pk > now) & (pk < now + z["remaining"][i])]
                if len(future):
                    wait[i] = future.min() - now
        np.savez(path, kills=z["kills"][ids], record=record[ids], wait=wait[ids])
        if m % 10 == 0:
            print("parsed", m, flush=True)
    assert m == 82 and np.isfinite(record).all()
    np.savez(FILE, kills=z["kills"], record=record, wait=wait)


CACHE_GRID = OUT / "gentianvalue-grid-local.npz"


def geometry(z, idx, goal):
    from scipy.spatial import cKDTree
    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    n = len(idx)
    x = z["x"][idx, 1].astype(float)
    live = x[:, :, 5] > 0
    arena = z["frame"].iloc[idx].reset_index(drop=True).copy()
    arena["seconds"] = z["seconds"][idx]
    smoke = clouds(arena)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    raw = np.linalg.norm(x[:, :, :3] - goal[:, None], axis=2)
    dist = raw.copy()
    sight = np.zeros_like(live)
    plant = np.zeros((n, 2))
    direct = plant.copy()
    guard = np.zeros((n, 10, 2))
    for m, sub in arena.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        err, node = tree.query(goal[sub])
        off, slot = tree.query(x[sub, :, :3])
        roots, inv = np.unique(node, return_inverse=True)
        for j in range(0, len(roots), 100):
            keep = (inv >= j) & (inv < j + 100)
            prox = dijkstra(adj.T, indices=roots[j : j + 100])[(inv[keep] - j)[:, None], slot[keep]]
            r = sub[keep]
            good = (off[keep] < 180) & (err[keep, None] < 180) & np.isfinite(prox)
            dist[r] = np.where(good, np.maximum(prox, raw[r]), raw[r])
        for k, nodes in enumerate(sites(m, tree.data, info["de_" + m])):
            lines = cKDTree(tree.data[nodes])
            paths = dijkstra(adj.T, indices=nodes, min_only=True)
            base = lines.query(goal[sub])[0]
            direct[sub, k] = base
            plant[sub, k] = np.where((err < 180) & np.isfinite(paths[node]), np.maximum(paths[node], base), base)
            base = lines.query(x[sub, :, :3])[0]
            guard[sub, :, k] = np.where((off < 180) & np.isfinite(paths[slot]), np.maximum(paths[slot], base), base)
        tri = np.fromfile(folder / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, j = np.where(live[sub])
        r = sub[q]
        eye = x[r, j, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, j, 11]
        chest = goal[r] + [0, 0, 45]
        sight[r, j] = clear(scene, eye, chest) & ~obscured(smoke, r, eye, chest)
        del mesh, scene, tri
    return np.c_[raw, dist, sight, direct, plant, guard.reshape(n, -1)]


def predictors(z, k, rec):
    mark, when, age, died, freeze = rec[k, :5].T
    assert mark.all() and (when <= z["tick"][k]).all()
    x = z["x"][k, 1].astype(float)
    live = x[:, :, 5] > 0
    home = rec[k, 5:]
    mirror = 2 * (x[:, :, :3] * live[:, :, None]).sum(1) / live.sum(1, keepdims=True).clip(1) - home
    if not CACHE_GRID.exists():
        a = geometry(z, k, home)
        b = geometry(z, k, mirror)
        np.savez(CACHE_GRID, kills=z["kills"][k], a=a, b=b, home=home)
    with np.load(CACHE_GRID) as f:
        np.testing.assert_array_equal(z["kills"][k], f["kills"])
        np.testing.assert_array_equal(home, f["home"])
        a, b = f["a"], f["b"]
    n = len(k)
    left = 115 - z["seconds"][k]
    base = np.c_[np.log1p(age), died, freeze, age == 0, died * np.exp(-age / 3), np.exp(-left.clip(0) / 12)]
    prior = z["x"][k, 0, :, :3]

    def block(point, data, straight=False, still=False, no_eye=False):
        raw = data[:, :10]
        gap = raw if straight else data[:, 10:20]
        seen = data[:, 20:30].astype(bool)
        site = data[:, 30:32] if straight else data[:, 32:34]
        guard = data[:, 34:].reshape(n, 10, 2)
        m = np.exp(-gap / 600) * live
        near = np.exp(-gap / 220) * live
        diff = point[:, None] - x[:, :, :3]
        approach = np.clip((np.linalg.norm(prior - point[:, None], axis=2) - raw) / 62, -1, 1)
        yaw = np.deg2rad(x[:, :, 3])
        face = (diff[..., 0] * np.cos(yaw) + diff[..., 1] * np.sin(yaw)) / np.linalg.norm(diff[..., :2], axis=2).clip(1)
        watch = seen * live * (face > 0.65) * (x[:, :, 14] < 0.2) * (x[:, :, 8] > 0) * (x[:, :, 9] == 0)

        def team(v):
            return v.reshape(n, 2, 5)

        def sums(v):
            return team(v).sum(2)

        eta = team(np.where(live, gap / 225, 80)).min(2)
        race = np.tanh((eta[:, 1] - eta[:, 0]) / 3)
        deadline = left - 3.2 - eta[:, 0] - site.min(1) / 225
        allowed = expit(-deadline / 2)
        arrival = (np.where(live[:, 5:, None], guard[:, 5:] / 225, 80)).min(1)
        opening = arrival - eta[:, :1] - site / 225
        extra = np.c_[
            sums(m),
            sums(near),
            sums(m * x[:, :, 5] / 100),
            race,
            eta.clip(max=15),
            allowed,
            allowed * race,
            np.exp(-site.min(1) / 700),
            np.tanh(opening.max(1) / 4),
            np.tanh(opening.min(1) / 4),
        ]
        if not still:
            extra = np.c_[extra, sums(m * approach), sums(m * face)]
        if not no_eye:
            extra = np.c_[extra, sums(seen * live), sums(watch), sums(watch * m)]
        return np.c_[base, extra]

    groups = dict(
        age=base,
        straight=block(home, a, straight=True),
        still=block(home, a, still=True),
        blind=block(home, a, no_eye=True),
        race=block(home, a),
        mirror=block(mirror, b),
    )
    loc = a[:, :5]
    fast = np.where(live[:, :5], loc, 9000).argmin(1)
    row = np.arange(n)
    best = loc[row, fast]
    nav = np.where(live[:, :5], a[:, 10:15], 9000).min(1)
    trend = ((np.linalg.norm(prior[row, fast] - home, axis=1) - best) / 62).clip(-1, 1)
    dz = np.abs(home[:, 2] - x[row, fast, 2])
    opportunity = expit((1225 - best) / 140)
    groups["reach"] = np.c_[
        groups["straight"],
        opportunity,
        expit((1225 - nav) / 140),
        np.tanh(dz / 110),
        trend,
        trend * opportunity,
        opportunity * (age < 0.5),
        expit((550 - best) / 115),
        np.exp(-best / 240),
    ]
    for g in groups.values():
        assert np.isfinite(g).all()
    return groups


def branch_features(z, k, groups):
    with np.load(OUT / "fuseclock-local.npz") as f:
        t = np.full(len(z["regular"]), np.inf)
        t[f["r"]] = f["tick"]
    post = t[z["r"]]
    label = np.isfinite(post) & (post > z["tick"])
    with np.load(ITEM) as f:
        item = f["fields"]
    x = z["x"][:, 1]
    live = x[:, :, 5] > 0
    n = len(live)
    held = live & item[:, :, 0]
    active = (held & item[:, :, 1]).any(1)
    zone = (held & item[:, :, 2]).any(1)
    left = (115 - z["seconds"]).clip(0)

    def teams(v):
        return (v * live).reshape(n, 2, 5).sum(2)

    counts = teams(np.ones_like(live))
    delta = counts[:, 0] - counts[:, 1]
    pressure = teams(x[:, :, 5])
    info = np.c_[
        counts,
        delta,
        delta == 0,
        pressure,
        teams(x[:, :, 7]),
        teams(item[:, :, 3]),
        held.any(1),
        zone,
        active,
        zone & active,
        teams(item[:, :, 2]),
        left,
        np.exp(-left / 10),
        left < 8,
        (left < 8) * delta,
        counts == 1,
    ]
    release = np.zeros((n, groups["race"].shape[1]))
    release[k] = groups["race"]
    return info, release, label, (left < 3.2) & ~active


def branch(z, pre, u, v, estimate, bundle, raw):
    info, release, plant, ban = bundle
    # Twelve site terms and five contest terms precede 17 postplant columns.
    access = raw["access"] * z["sign"][:, None]
    feat = np.c_[info, access[:, -34:-17], release]
    features = feat[pre]
    fitrows = u[pre]
    tests = v[pre]
    forecast = estimate[pre]
    m = intercept(design(np.c_[features, forecast], fitrows))
    p = expit(m[tests] @ fit(m[fitrows], plant[pre[fitrows]].astype(float), 120))
    components = []
    for sign in [False, True]:
        fitmask = fitrows & (plant[pre] == sign)
        w = intercept(design(features, fitmask))
        beta = fit(w[fitmask], z["frame"].win.to_numpy(float)[pre[fitmask]], 300, forecast[fitmask])
        components.append(expit(forecast[tests] + w[tests] @ beta))
    a, b = components
    return a + (b - a) * p, a + (b - a) * p * ~ban[pre[tests]]


def panel(z, d, s, k, groups, raw, pick, bundle, pre):
    r = z["r"]
    y = d.win.to_numpy(float)
    won = np.where(z["sign"] > 0, y[r], 1 - y[r])
    with np.load(CACHE) as f:
        ids = f["codes"]
        overlap = f["overlap"]
    with np.load(OUT / f"dahliavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        access = f["access"]
    win = {key: access.copy() for key in [*groups, "access", "flip", "half", "price", "hard", "combined"]}
    pickup = {key: np.full(len(r), np.nan) for key in [*groups, "flip", "resource"]}
    covered = np.zeros(len(k))
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for tr, te in zip(train, test, strict=True):
        if s == "clean":
            tr = tr & (overlap[np.unique(ids[te])].max(0)[ids] == 0)
        u = tr[r] & z["open"]
        a = u[k]
        b = te[r[k]]
        if not te[r[pre]].any():
            continue
        assert not (a & b).any()
        covered[b] += 1
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        reg = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(reg, y[tr], 100)) * z["sign"]
        x = intercept(design(raw["access"], u))
        beta = fit(x[u], won[u], 300, prior[u])
        estimate = (prior + x @ beta) * z["sign"]
        base = estimate[k]
        target = pre[te[r[pre]]]
        np.testing.assert_allclose(expit(estimate[target]), access[target], atol=1e-8)
        win["price"][target], win["hard"][target] = branch(z, pre, u, te[r], estimate, bundle, raw)
        if not b.any():
            continue
        q = k[b]
        np.testing.assert_allclose(expit(base[b]), access[q], atol=1e-8)
        alive = z["x"][k, 1, :, 5] > 0
        ht = z["x"][k, 1, :, 5].reshape(len(k), 2, 5).sum(2)
        stock = np.c_[alive.reshape(len(k), 2, 5).sum(2), ht, z["seconds"][k], z["sign"][k]]
        for key in ["resource", *groups, "flip"]:
            v = groups.get(key, groups["race"])
            if key == "flip":
                v = v.copy()
                v[b] = groups["mirror"][b]
            if key != "resource":
                m = intercept(design(v, a))
                coef = fit(m[a], y[r[k[a]]], 180, base[a])
                win[key][q] = expit(base[b] + m[b] @ coef)
            features = stock if key == "resource" else np.c_[stock, v]
            m = intercept(design(features, a))
            coef = fit(m[a], pick[a].astype(float), 100)
            pickup[key][q] = expit(m[b] @ coef)
    np.testing.assert_array_equal(covered, 1)
    win["half"] = (access + win["race"]) / 2
    win["combined"] = (win["race"] + win["hard"]) / 2
    return win, pickup


def main():
    z = read()
    if not FILE.exists():
        extract(z)
    ground(z)
    d, h = development()[:2]
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        rec = f["record"]
        wait = f["wait"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        held = (f["fields"][:, :, 0] & (z["x"][:, 1, :, 5] > 0)).any(1)
    candidate = z["open"] & ~z["plant"]
    pre = np.flatnonzero(candidate)
    usable = candidate & ~held & (rec[:, 0] > 0)
    k = np.flatnonzero(usable)
    print(
        "pre,unheld,reported,held conflicts,distinct releases",
        len(pre),
        sum(candidate & ~held),
        len(k),
        sum(candidate & held & (rec[:, 0] > 0)),
        len(np.unique(np.c_[z["r"][k], rec[k, 1]], axis=0)),
        flush=True,
    )
    groups = predictors(z, k, rec)
    bundle = branch_features(z, k, groups)
    head = pre[first(z["r"][pre], z["tick"][pre], -pre)]
    initial = k[first(z["r"][k], z["tick"][k], -k)]
    pick = wait <= 320
    scopes = dict(
        pre=pre,
        first=head,
        dropped=k,
        initial=initial,
        late=k[z["seconds"][k] >= 90],
        fresh=k[rec[k, 2] == 0],
        death=k[rec[k, 3] > 0],
        placed=k[rec[k, 3] == 0],
    )
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        win, pickup = panel(z, d, s, k, groups, raw, pick[k], bundle, pre)
        for task, bank, target in [("win", win, d.win.to_numpy(float)[z["r"]]), ("pickup", pickup, pick.astype(float))]:
            ref = "access" if task == "win" else "resource"
            for scope, ix in scopes.items():
                if task == "pickup" and scope in ("pre", "first"):
                    continue
                if s != "strict" and scope not in ("pre", "first", "initial", "dropped"):
                    continue
                pairs = [(ref, "race")]
                if task == "win" and scope in ("pre", "first", "dropped"):
                    pairs.extend(
                        [("access", "price"), ("access", "hard"), ("access", "combined"), ("race", "combined")]
                    )
                if scope == "dropped":
                    pairs.extend(
                        [
                            (ref, "reach"),
                            ("straight", "reach"),
                            (ref, "age"),
                            ("age", "race"),
                            ("straight", "race"),
                            ("blind", "race"),
                            ("still", "race"),
                            ("mirror", "race"),
                            ("flip", "race"),
                        ]
                    )
                    if task == "win":
                        pairs.append(("access", "half"))
                frame = z["frame"].iloc[ix].reset_index(drop=True)
                n = len(rows)
                evaluate(
                    rows,
                    s,
                    "kill",
                    scope,
                    frame,
                    target[ix],
                    {key: p[ix] for key, p in bank.items()},
                    pairs,
                    np.ones(len(ix)),
                    task=task,
                )
                for row in rows[n:]:
                    row.update(
                        inventory_conflicts=(held[ix] & (rec[ix, 0] > 0)).sum(),
                        unheld=(~held[ix]).sum(),
                        located=usable[ix].sum(),
                        picks_in_5s=(pick[ix] & usable[ix]).sum(),
                    )
                if scope == "dropped" or (scope == "pre" and s == "strict"):
                    row = rows[n]
                    print(
                        s,
                        task,
                        scope,
                        len(ix),
                        *(round(row[key], 6) for key in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
        if s == "strict":
            for j in k[np.argsort(-abs(win["race"][k] - win["access"][k]))[:6]]:
                print(
                    "case",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    z["seconds"][j],
                    rec[j, :5],
                    win["access"][j],
                    win["race"][j],
                    z["frame"].win.iat[j],
                    pickup["race"][j],
                    wait[j],
                )
    pd.DataFrame(rows).to_csv(OUT / "gentianvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

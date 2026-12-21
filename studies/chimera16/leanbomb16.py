"""Forecast C4 access when the current development inventory has no holder.

One row per preplant clock without a holder. Use unresolved drops through
that tick. Supplement the 198 clocks lacking a post-freeze event with the
same demo's spawn, drop and pickup packets before the cutoff. Subsequent
pickup tick, collector, coordinates, plant and winner are outcomes only.

Estimate where a pickup might occur, not the physical landing point of a
C4 model. Fit XY offsets on one successful collection per training drop,
cross-fitting those predictions inside training series as well. A second
model competes five current T slots against no recovery in five seconds.
The access control uses groundguard's potential line to a player at
the release origin, not the explosive itself. The freeze-time supplement
lacks that measurement and has a separate missing flag. The projected
marker adjusts each player's straight distance and preserves the old
route detour; it does not model bounces, collisions or new navigation.
Plant means within 20 seconds. Recency refits pressplant16's state
including pressure and C4 history on these same unheld clocks.
All rates are snapshot-weighted; intervals resample held series on fixed
forecasts. No claims about player awareness or causal effects.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from gapradar16 import sites
from gapsitegrid16 import routes
from groundrace16 import fit as race
from history16 import OUT, development, load_forecasts
from objectives15 import DemoParser, sources
from pairpaths16 import graph
from pressplant16 import inputs as press
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from social16 import peer_index

os.environ["RAYON_NUM_THREADS"] = "1"


def missing(d, r):
    """Recover pre-freeze drop origins. Only later picks enter the labels."""
    df = d.iloc[r].reset_index(drop=True)
    paths = {name: path for path, name in sources()}
    records = []
    for (s, m), ids in df.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz")["rounds"]
        parser = DemoParser(str(paths[f"{s}/{m}"]))
        ev = dict(
            parser.parse_events(
                ["bomb_pickup", "bomb_dropped", "player_spawn"], player=["team_num", "X", "Y", "Z", "yaw"]
            )
        )
        spawn = ev["player_spawn"]
        drops = ev["bomb_dropped"]
        picks = ev["bomb_pickup"]
        for j in ids:
            row = df.iloc[j]
            start, end = bounds[row["round"] - 1]
            now = start + int(row.seconds * 64)
            before = spawn[(spawn.tick <= start) & (spawn.user_team_num == 2) & spawn.user_steamid.notna()]
            before = before.sort_values("tick").drop_duplicates("user_name", keep="last").tail(5)
            lower = before.tick.min()
            team = before.sort_values("user_steamid").user_name.tolist()
            assert len(team) == 5, (s, m, row["round"])
            prev = drops[(drops.tick >= lower) & (drops.tick <= now) & (drops.user_team_num == 2)]
            assert len(prev), (s, m, row["round"], now)
            drop = prev.sort_values("tick").iloc[-1]
            assert not ((picks.tick > drop.tick) & (picks.tick <= now)).any()
            wait = -1
            who = 5
            pos = np.full(3, np.nan)
            after = picks[(picks.tick > now) & (picks.tick < end) & (picks.user_team_num == 2)]
            if len(after):
                pick = after.sort_values("tick").iloc[0]
                wait = int(pick.tick - now)
                if pick.user_name not in team:
                    active = parser.parse_ticks(["team_num", "health"], ticks=[int(start)])
                    team = active[(active.team_num == 2) & (active.health > 0)].sort_values("steamid").name.tolist()
                    assert len(team) == 5 and pick.user_name in team, (s, m, row["round"], team, pick.user_name)
                who = team.index(pick.user_name)
                pos = pick[["user_X", "user_Y", "user_Z"]].to_numpy(float)
            records.append(
                dict(
                    row=r[j],
                    age=(now - drop.tick) / 64,
                    death=False,
                    x=drop.user_X,
                    y=drop.user_Y,
                    z=drop.user_Z,
                    yaw=drop.user_yaw,
                    wait=wait,
                    picker=who,
                    px=pos[0],
                    py=pos[1],
                    pz=pos[2],
                    before=drop.tick < start,
                )
            )
    return pd.DataFrame(records).sort_values("row").reset_index(drop=True)


def records(d, h, r):
    from scipy.sparse.csgraph import dijkstra

    tab = pd.read_pickle(OUT / "groundclock-local.pkl")
    need = np.setdiff1d(r, tab.row)
    path = OUT / "leanbomb-freeze-local.npz"
    if not path.exists():
        raw = missing(d, need)
        np.testing.assert_array_equal(raw.row, need)
        assert raw.before.all() and (raw.age >= d.seconds.to_numpy()[need]).all()
        assert np.isfinite(raw[["x", "y", "z", "yaw"]]).all().all()
        np.savez_compressed(path, **{k: raw[k].to_numpy() for k in raw})
    with np.load(path) as f:
        extra = pd.DataFrame(dict(f))
    np.testing.assert_array_equal(extra.row, need)
    assert (extra.age >= d.seconds.to_numpy()[need]).all()
    print("supplement", len(extra), int(extra.before.sum()), flush=True)
    assert extra.before.all(), extra[~extra.before]
    frames = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    # Audit positive supplement labels against subsequent inventory.
    # These samples are never used in the forecasts.
    snapshots = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    ticks = d.seconds.to_numpy() * 64
    for event in extra.itertuples():
        if not 0 < event.wait <= 320:
            continue
        u = np.flatnonzero(frames == frames[event.row])
        lag = ticks[u, None] - 32 * np.arange(16, -1, -1) - ticks[event.row] - event.wait
        check = snapshots[u, :, :, 0][(lag >= 0) & (lag < 32)]
        assert len(check) and (check[:, event.picker] == 1).all()
    tab["wait"] = np.load(OUT / "groundwait-local.npy")
    tab["before"] = False
    tab["mx"] = tab["my"] = 0.0
    extra["mx"] = extra["my"] = 0.0
    for kind, death in (("recovergrid", True), ("tossgrid", False)):
        with np.load(OUT / f"{kind}-local.npz") as z:
            index = {(frames[j], round(64 * c)): u for u, (j, c) in enumerate(zip(z["r"], z["clock"], strict=True))}
            use = tab.death == death
            ticks = ((d.seconds.to_numpy()[tab.row[use]] - tab.age[use].to_numpy()) * 64).astype(int)
            rows = np.array([index[key] for key in zip(frames[tab.row[use]], ticks, strict=True)])
            # Input fields end at the release. Do not filter on confirmation.
            x = z["x"][rows]
            i = np.arange(len(rows))
            j = z["who"][rows]
            p = x[i, -2, j]
            tab.loc[use, "yaw"] = p[:, 3]
            tab.loc[use, ["mx", "my"]] = p[:, :2] - x[i, 1, j, :2]
            # Only labels below.
            tab.loc[use, ["px", "py", "pz"]] = z["pickup_xyz"][rows]
            tab.loc[use, "picker"] = z["picker"][rows]
            wait = z["wait"][rows]
            left = wait - tab.age[use].to_numpy() * 64
            np.testing.assert_array_equal(np.where(wait > 0, left, -1), tab.wait[use])
    known = np.where((tab.wait > 0) & (tab.wait <= 320), tab.picker, 5)
    np.testing.assert_array_equal(known, np.load(OUT / "groundwho-local.npy"))
    both = pd.concat([tab, extra], ignore_index=True).sort_values("row").reset_index(drop=True)
    np.testing.assert_array_equal(both.row, r)
    xyz = both[["x", "y", "z"]].to_numpy(float)
    assert np.isfinite(xyz).all()
    line = np.linalg.norm(h[r, -3::2, :, :3] - xyz[:, None, None], axis=-1)
    route = line.copy()
    seen = np.zeros((len(r), 10))
    mask = ~both.before.to_numpy()
    with np.load(OUT / "groundguard-local.npz") as cache:
        np.testing.assert_array_equal(cache["ix"], r[mask])
        np.testing.assert_allclose(line[mask], cache["line"], atol=0.002)
        route[mask] = cache["route"]
        seen[mask] = cache["sight"][:, 1, :, 1]
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    objective = np.zeros((len(r), 2))
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        for k, nodes in enumerate(sites(m, tree.data, info["de_" + m])):
            objective[ix, k] = routes(tree, adj, nodes, xyz[ix])[0][:, 0]
        q = ix[~mask[ix]]
        if not len(q):
            continue
        err, dest = tree.query(xyz[q])
        off, node = tree.query(h[r[q], -3::2, :, :3])
        ds = dijkstra(adj.T, indices=dest)[np.arange(len(q))[:, None, None], node]
        ok = (err[:, None, None] < 180) & (off < 180) & np.isfinite(ds)
        route[q] = np.where(ok, np.maximum(line[q], ds), line[q])
    return both, xyz, line, route, seen, objective


def center(table, xyz, round_id, series):
    """Model the future collector's XY in release coordinates, once per drop."""
    rad = np.deg2rad(table.yaw.to_numpy())
    direction = np.stack([np.cos(rad), np.sin(rad)], axis=1)
    motion = table[["mx", "my"]].to_numpy() / 100
    motion /= np.linalg.norm(motion, axis=1, keepdims=True).clip(min=1)
    f = np.stack([direction, motion], 2)
    death = table.death.to_numpy().astype(float)
    X = np.concatenate([f, f * death[:, None, None]], axis=2)
    y = table[["px", "py"]].to_numpy() - xyz[:, :2]
    have = table.wait.to_numpy() > 0
    assert np.isfinite(X).all() and np.isfinite(y[have]).all()
    ids = round_id

    def predict(a, b):
        out = np.zeros((len(a), 2))
        groups = pd.factorize(series[a])[0] % 3
        tr = np.flatnonzero(a)
        for train, test in [(tr[groups != k], tr[groups == k]) for k in range(3)] + [(tr, np.flatnonzero(b))]:
            use = train[have[train]]
            _, index = np.unique(ids[use], return_index=True)
            use = use[index]
            model = Ridge(alpha=10, fit_intercept=False).fit(X[use].reshape(-1, 4), y[use].ravel())
            out[test] = X[test] @ model.coef_
        return out

    return predict


def summarize(X, Z, target):
    sc = StandardScaler().fit(X)
    train, test = sc.transform(X), sc.transform(Z)
    model = LogisticRegression(C=0.02, max_iter=100, solver="newton-cholesky").fit(train, target)
    return model.predict_proba(test)[:, 1]


def evaluate(d, h, n, r, baseline, tab, xyz, line, route, seen, sites):
    m = len(r)
    i = np.arange(m)
    x = h[r, -1]
    live = x[:, :, 5] > 0
    clock = d.seconds.to_numpy()[r]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    uid = pd.factorize(pd.MultiIndex.from_arrays([group, np.rint((clock - tab.age.to_numpy()) * 64)]))[0]
    series = d.series.to_numpy()[r]
    age = tab.age.to_numpy()
    death = tab.death.to_numpy()
    wait = tab.wait.to_numpy()
    picked = (wait > 0) & (wait <= 320)
    who = np.where(picked, tab.picker.to_numpy(), 5).astype(int)
    assert live[picked, who[picked]].all()
    plant = np.load(OUT / "plantregion-local.npz")["delay"][r] <= 20
    win = d.win.to_numpy(int)[r]
    marker = center(tab, xyz, uid, series)
    outcome = tab[["px", "py"]].to_numpy()
    peer = peer_index(live)[:, :5]
    with np.load(OUT / "pressgrid-local.npz") as z:
        access = z["dist"][r, :, -1, :, 0]
    close = np.exp(-access / 1200) * live[:, None]
    strength = close[:, :, :5].sum(2) - close[:, :, 5:].sum(2)
    objective = sites.argmin(1)
    shortest = sites.min(1)
    local = strength[i, objective]
    pressure = np.c_[baseline, tab.before, death, np.log1p(age), age < 1]
    radius = np.exp(-shortest / 1000)
    place = np.c_[pressure, shortest / 1000, radius, local, local * radius]

    def nearest(dist):
        return np.where(live, dist, 1e5).reshape(m, 2, 5).min(2)

    def metrics(distance):
        own, enemy = nearest(distance).T
        return np.c_[
            place,
            np.log1p(own / 250),
            np.log1p(enemy / 250),
            np.exp(-own / 500),
            np.exp(-enemy / 500),
            np.tanh((enemy - own) / 550),
            np.exp(-(shortest + own) / 1000),
        ]

    reach = metrics(route[:, 1])
    shift = ((route[:, 0] - route[:, 1]) / 250).clip(-1, 1)
    weight = np.exp(-route[:, 1] / 650) * live

    def pools(values):
        a = values * weight
        return np.c_[a[:, :5].sum(1), a[:, 5:].sum(1), a[:, :5].max(1), a[:, 5:].max(1)]

    state = np.c_[reach, pools(shift), pools(seen)]
    roster = x[:, :5]
    speed = np.linalg.norm(x[:, :, :3] - h[r, -2, :, :3], axis=2) / 125
    truth = dict(pickup=picked.astype(int), plant=plant.astype(int), win=win)
    designs = dict(recency=baseline, event=pressure, sites=place, line=metrics(line[:, 1]), route=reach, access=state)

    def geometry(offset):
        target = xyz.copy()
        target[:, :2] += offset
        vec = target[:, None, :] - x[:, :, :3]
        angle = np.deg2rad(x[:, :, 3]) - np.arctan2(vec[:, :, 1], vec[:, :, 0])
        direct = np.linalg.norm(vec, axis=2)
        adjusted = direct + route[:, 1] - line[:, 1]
        eta = np.exp(-adjusted / 600) * live
        motion = (np.linalg.norm(target[:, None, :] - h[r, -3, :, :3], axis=2) - direct).clip(-250, 250) / 250
        advance = motion * eta
        alignment = np.cos(angle) * eta
        features = np.stack(
            [
                np.ones_like(eta),
                eta,
                eta**3,
                np.log1p(adjusted / 250),
                np.exp(-direct / 220),
                motion,
                advance,
                alignment,
                speed,
                seen,
            ],
            axis=-1,
        )[:, :5]
        context = np.c_[death, age < 1, np.log1p(age), nearest(adjusted) / 1200, clock / 100, live[:, :5].sum(1)]
        expanded = np.broadcast_to(context[:, None, :], (m, 5, context.shape[1]))
        joint = np.concatenate([features, expanded, features[:, :, [1, 6, 7]] * death[:, None, None]], 2)
        distances = nearest(adjusted)
        extra = np.c_[state, np.exp(-distances / 600), advance[:, :5].max(1), alignment[:, :5].max(1)]
        return joint, extra

    # The candidate branch uses each T's current strength and access to the
    # nearer objective of the dropper. Keep no-pickup as an explicit outcome.
    candidate = np.stack(
        [
            np.ones_like(roster[:, :, 5]),
            roster[:, :, 5] / 100,
            roster[:, :, 7] / 5000,
            close[i, objective, :5],
            weight[:, :5],
            shift[:, :5],
        ],
        axis=2,
    )
    choices = np.pad(candidate, ((0, 0), (0, 1), (0, 0)))
    report = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        predictions = {task: {} for task in truth}
        named = {model: np.zeros((m, 6)) for model in ("origin", "projected", "reversed")}
        offset = np.zeros((m, 2))
        count = np.zeros(m, int)

        def store(task, name, b, p, predictions=predictions):
            v = predictions[task].setdefault(name, np.full(m, np.nan))
            v[b] = p

        for a, b in sets(d, n, r, split):
            count[b] += 1
            estimate = marker(a, b)
            offset[b] = estimate[b]
            fitted = dict(designs)
            for name, change in (("origin", 0 * estimate), ("projected", estimate), ("reversed", -estimate)):
                joint, flat = geometry(change)
                named[name][b] = race(joint, live[:, :5], who, a, b)
                fitted[name] = flat
            q = named["projected"][b]
            peer_q = np.c_[q[np.arange(len(q))[:, None], peer[b]], q[:, 5]]
            assert np.allclose(peer_q.sum(1), 1)
            for task, label in truth.items():
                for name, z in fitted.items():
                    store(task, name, b, summarize(z[a], z[b], label[a]))
                if task == "pickup":
                    store(task, "race", b, 1 - q[:, 5])
                    continue
                # All six values use identical pre-cutoff features. Only the
                # training rows pick the actual future collector.
                scale = StandardScaler().fit(fitted["projected"][a])
                tr = scale.transform(fitted["projected"][a])
                te = scale.transform(fitted["projected"][b])
                model = LogisticRegression(C=0.02, solver="newton-cholesky").fit(
                    np.c_[tr, choices[i[a], who[a]]], label[a]
                )
                k = tr.shape[1]
                value = expit(
                    (te @ model.coef_[0, :k] + model.intercept_[0])[:, None] + choices[b] @ model.coef_[0, k:]
                )
                for name, p in (("named", q), ("peer", peer_q)):
                    store(task, name, b, (p * value).sum(1))
        np.testing.assert_array_equal(count, use)
        for p in named.values():
            np.testing.assert_allclose(p[use].sum(1), 1)
            assert not p[:, :5][~live[:, :5]].any()
        for scope, mask in (
            ("all", use),
            ("death", use & death),
            ("release", use & ~death),
            ("fresh", use & (age < 1)),
            ("older", use & (age >= 1)),
            ("freeze", use & tab.before.to_numpy()),
        ):
            if mask.sum() < 10:
                continue
            diff = setup(d, r[mask])
            for task, label in truth.items():
                p = predictions[task]
                pairs = [
                    ("event", "recency"),
                    ("sites", "event"),
                    ("line", "sites"),
                    ("route", "line"),
                    ("access", "route"),
                    ("access", "recency"),
                    ("projected", "access"),
                    ("projected", "origin"),
                    ("projected", "reversed"),
                    ("projected", "recency"),
                ]
                if task == "pickup":
                    pairs.extend([("race", "projected"), ("race", "recency")])
                else:
                    pairs.extend([("named", "projected"), ("named", "peer"), ("named", "recency")])
                for name, ref in pairs:
                    y = label[mask]
                    err = (p[name][mask] - y) ** 2
                    base = (p[ref][mask] - y) ** 2
                    assert np.isfinite(err).all()
                    report.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=name,
                            ref=ref,
                            n=len(y),
                            actual=y.mean(),
                            expected=p[name][mask].mean(),
                            baseline=base.mean(),
                            loss=err.mean(),
                            **diff(base - err),
                        )
                    )
            for name, p in named.items():
                target = np.eye(6)[who[mask]]
                loss = ((p[mask] - target) ** 2).sum(1)
                base = ((named["origin"][mask] - target) ** 2).sum(1)
                u = mask & picked
                guessed = p[u, :5].argmax(1)
                nearest_t = np.where(live[u, :5], route[u, 1, :5], np.inf).argmin(1)
                report.append(
                    dict(
                        split=split,
                        scope=scope,
                        task="who",
                        model=name,
                        ref="origin",
                        n=mask.sum(),
                        baseline=base.mean(),
                        loss=loss.mean(),
                        hits=(guessed == who[u]).sum(),
                        nearest_hits=(nearest_t == who[u]).sum(),
                        picks=u.sum(),
                        **diff(base - loss),
                    )
                )
            # Use one forecast per recovered drop for marker error.
            j = np.flatnonzero(mask & (wait > 0))
            if len(j) > 5:
                j = j[np.unique(uid[j], return_index=True)[1]]
                for name, change in (("projected", offset), ("reversed", -offset)):
                    base = np.linalg.norm(xyz[j, :2] - outcome[j], axis=1)
                    err = np.linalg.norm(xyz[j, :2] + change[j] - outcome[j], axis=1)
                    report.append(
                        dict(
                            split=split,
                            scope=scope,
                            task="collector_xy",
                            model=name,
                            ref="origin",
                            n=len(j),
                            baseline=base.mean(),
                            loss=err.mean(),
                            **setup(d, r[j])(base - err),
                        )
                    )
        print(split, use.sum(), flush=True)
    return pd.DataFrame(report)


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    meta, forms = press(d, h)
    unheld = ~meta["held"]
    r = meta["r"][unheld]
    assert len(r) == 5199
    out = evaluate(d, h, n, r, forms["recency"][unheld], *records(d, h, r))
    out.round(8).to_csv(OUT / "leanbomb.csv", index=False)
    print(
        out.query("scope=='all' and model=='projected' and ref in ('recency','origin')").round(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()

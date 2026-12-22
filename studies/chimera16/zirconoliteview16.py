"""Zirconolite. Can an escort beat a reinforcing defender to a shot?

Development spectator forecast. Quartz one-player leads one quarter
second after a unique firearm kill. Require preplant, a known live
T carrier at the kill, at least one other T alive, and a surviving
CT within 2200 directed units of the carrier's closer radar site.
All living noncarriers are potential escorts regardless of position.
Keep every eligible CT, including standstill, early fire and early
round ends. The C4 can change hands during the quarter second.

Primary: strict Brier for an escort getting the first gun HP exchange
with this CT before any opposing gun HP to the carrier. Within 6s and
strictly before plant, require a unique first damaging direction and
source/target, and no carrier death yet. All other cases score zero.
No later outcome defines eligibility. Save adds carrier survival and
freedom from gun HP through one further second or round end. Entry is
CT getting first damage on any T before plant. Unanswered adds surviving
without receiving gun HP through one further second and no plant in
12 seconds. Neither is a causal claim. Late requires at least 1s before
the CT exchange. Multiple CTs and multiple clocks per round are possible.

Compare static against projected moving lines accounting for the C4
approach, preserving estimated smoke, flash, heading, posture and scope.
Sample standing and eight headings via Bayberry. Weight each by recent
motion and progress in directed distance to the likely site. Project
arms independently but compare whether a particular CT position opens
both an opportunity on the carrier and a line to an escort. Aim, rays,
inventory and heading are proxies, not observed perception or intent.

Route compared to Static is the primary comparison. Flat removes
both movement and destination preference. Other picks the other site.
Lag uses the preceding 375 ms for motion. Wrong rotates the prospective
rival assignment while preserving current geometry. No_smoke removes
smoke from projection only. All use the same roster and decision clock.

Separate marginal forecasts need not sum to one. Competing uses seven
exclusive outcomes (three directions by two horizons plus none) per CT.
Its time and direction controls project only the named component.
Opponent identification uses the same common event mass, which includes
ties, but scores tied identities as none. For competing identity models
compare centering every feature among surviving Ts with pooled fitting.
Delayed alerts require first gun HP involving the CT at 64..384 ticks.
An unrelated exchange can occur in the meantime. Saved and denied in
call summaries count correct calls only. Slot arrays and features never
incorporate player names. The observed outcome table is retrospective.

Ridge fits within outer training blocks. Strict excludes event, teams,
and map, Teams permits map and Maps excludes map alone. Gain is reduced
Brier, or observed minus expected rate for alerts. Series intervals
with predictions held fixed. Secondary comparisons exploratory. Printed
slots one-based with zero absent. All times use 64 ticks per second.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import probes
from camelliaview16 import first
from exactbridge16 import partners
from gapradar16 import sites
from history16 import OUT
from pairpaths16 import graph
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import softmax
from seleniteview16 import roll
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tourmaliniteview16 import data, labels
from varisciteview16 import ridge


def setup():
    d, t, e = data()
    eligible = t["held"] & (t["live"][:, :5].sum(1) >= 2)
    t = {k: w[eligible] for k, w in t.items()}
    y, delay, _ = labels(d, t, e)
    return d, t, y, delay


def ground(t, y, delay):
    # Event labels only. No future identity enters inference inputs.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    a, i = t["a"], t["i_ct"]
    n = len(a)
    escort, entry, blocked, tie = np.zeros((4, n), bool)
    source, other = np.full((2, n), -1)
    lag, carrier_harm, carrier_down, retaliation, ct_down = np.full((5, n), 999)
    for k, row in enumerate(a):
        r = t["r"][row]
        l, h = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, att, vic, gun, kind, hp = raw[l:h].T
        dt = tick - t["tick"][row]
        hit = (dt > 0) & (kind == 0) & (gun == 1) & (hp > 0) & (att >= 0) & (vic >= 0) & (att // 5 != vic // 5)
        death = (kind == 1) & (dt > 0)
        carrier = t["slot"][row]
        ct = i[k]
        carrier_harm[k] = dt[hit & (vic == carrier)].min(initial=999)
        carrier_down[k] = dt[death & (vic == carrier)].min(initial=999)
        ct_down[k] = dt[death & (vic == ct)].min(initial=999)
        retaliation[k] = dt[hit & (vic == ct)].min(initial=999)
        event = hit & ((vic == ct) | (att == ct)) & (dt <= 384) & (dt < delay[row])
        if not event.any():
            continue
        lag[k] = dt[event].min()
        idx = event & (dt == lag[k])
        pairs = np.unique(np.c_[att[idx], vic[idx]], axis=0)
        if len(pairs) != 1:
            tie[k] = True
            continue
        j, b = pairs[0]
        source[k] = j
        other[k] = b
        escort[k] = (b == ct) & (j != carrier) & (carrier_harm[k] > lag[k]) & (carrier_down[k] > lag[k])
        entry[k] = j == ct
        blocked[k] = (b == ct) & (j != carrier)
    t.update(
        source_id=source,
        target_id=other,
        lag=lag,
        carrier_harm=carrier_harm,
        ct_down=ct_down,
        carrier_down=carrier_down,
        retaliation=retaliation,
    )
    save = escort & (carrier_harm > lag + 64) & (carrier_down > lag + 64)
    deny = entry & (retaliation > lag + 64) & (ct_down > lag + 64) & ~y["plant"][a]
    print("CT opportunities, ties, escort, entry", n, tie.sum(), escort.sum(), entry.sum())
    return dict(
        escort=escort,
        save=save,
        late=escort & (lag >= 64),
        plant=escort & y["plant"][a],
        entry=entry,
        deny=deny,
        exchange=lag < 999,
        any_escort=blocked,
        ct_win=~y["t_win"][a],
    )


def align(x, sight):
    """Directional field and aiming weight. sight axes are CT heading, T heading."""
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))], 1)
    z = (forward[:, None, :] * sight).sum(2)
    bh = np.abs((side[:, None, :] * sight).sum(2))
    bv = np.abs((np.cross(forward, side)[:, None, :] * sight).sum(2))
    scope = x[:, 10, None] > 0
    face = (bh < z * np.where(scope, 0.45, 4 / 3)) & (bv < z * np.where(scope, 0.3, 0.75))
    dot = z / np.linalg.norm(sight, axis=2).clip(min=1)
    sharp = np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 15)
    ready = (x[:, 8, None] > 0) & (x[:, 9, None] == 0)
    return face * (x[:, 14, None] <= 0) * (0.2 + 0.8 * sharp) * (0.4 + 0.6 * ready)


def sightlines(scene, smoke, r, p, q, ct, ts):
    start = p[:, np.repeat(np.arange(9), 9)].copy()
    end = q[:, np.tile(np.arange(9), 9)].copy()
    start[:, :, 2] += 64 - 18 * ct[:, None, 11]
    end[:, :, 2] += 64 - 18 * ts[:, None, 11]
    a = start.reshape(-1, 3)
    b = end.reshape(-1, 3)
    line = clear(scene, a, b)
    masked = obscured(smoke, np.repeat(r, 81), a, b)
    reach = line.reshape(-1, 81)
    veil = masked.reshape(-1, 81)
    angle = align(ct, end - start)
    defense = align(ts, start - end)
    return np.stack(
        [reach, reach & ~veil, angle * (reach & ~veil), defense * (reach & ~veil), angle * reach, defense * reach], 2
    ).reshape(-1, 9, 9, 6)


def simulate(d, t):
    x = t["x"][:, 1]
    n = len(x)
    mixed = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    smoke = clouds(mixed)
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    weights = {k: np.zeros((n, 10, 9), "f") for k in ("route", "flat", "other", "reverse", "lag", "walk")}
    lines = np.zeros((n, 5, 5, 9, 9, 6), "f")
    distances = np.zeros((n, 10, 9, 2), "f")
    focus = np.zeros(n, int)
    for name, ix in mixed.groupby("map").indices.items():
        nav = root / "navs" / f"de_{name}.json"
        live = t["live"][ix]
        spot = probes(nav, x[ix], live)
        tree, adj = graph(nav)
        err, node = tree.query(spot)
        for site, ids in enumerate(sites(name, tree.data, info["de_" + name])):
            route = dijkstra(adj.T, indices=ids, min_only=True)[node]
            direct = cKDTree(tree.data[ids]).query(spot)[0]
            distances[ix, :, :, site] = np.where((err < 180) & np.isfinite(route), np.maximum(route, direct), direct)
        focus[ix] = distances[ix, t["slot"][ix], 0].argmin(1)
        route = distances[ix, :, :, focus[ix]]
        opposite = distances[ix, :, :, 1 - focus[ix]]
        delta = spot - x[ix, :, None, :3]
        mag = np.linalg.norm(delta, axis=3)

        def advance(z):
            return ((z[:, :, :1] - z) / 180).clip(-1, 1)

        current = t["pos"][ix]
        recent = (current[:, 2] - current[:, 1]) * t["history"][ix, 1, :, None]
        past = (current[:, 1] - current[:, 0]) * (t["history"][ix, 0] & t["history"][ix, 1])[:, :, None]
        tilt = (delta * recent[:, :, None]).sum(3) / mag.clip(min=1) / 94
        old = (delta * past[:, :, None]).sum(3) / mag.clip(min=1) / 94
        still = 1.8 * (np.arange(9) == 0) - mag / 450
        bias = 1.8 * tilt.clip(-1, 1)
        toward = 1.3 * advance(route)
        for key, z in dict(
            route=bias + toward,
            flat=0.0,
            walk=bias,
            other=bias + 1.3 * advance(opposite),
            reverse=-bias + toward,
            lag=1.8 * old.clip(-1, 1) + toward,
        ).items():
            weights[key][ix] = softmax(still + z, axis=2)
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h, b, j = np.where(live[:, 5:, None] & live[:, None, :5])
        for m in range(0, len(h), 1200):
            part = slice(m, m + 1200)
            r = ix[h[part]]
            i = b[part] + 5
            k = j[part]
            lines[r, i - 5, k] = sightlines(scene, smoke, r, spot[h[part], i], spot[h[part], k], x[r, i], x[r, k])
        del mesh, scene, tri
    u = np.arange(n)
    distance = distances[u, :, 0, focus]
    live = t["live"]
    a, i = np.where(live & (np.arange(10) >= 5) & (distance <= 2200))
    t.update(a=a, i_ct=i, distance=distance, focus=focus, other_site=distances[u, :, 0, 1 - focus])
    return lines[a, i - 5], weights


def features(t, lines, weights):
    a, i = t["a"], t["i_ct"]
    n = len(i)
    u = np.arange(n)
    x = t["x"][:, 1]
    g = t["geom"][:, 1]
    c = t["slot"][a]
    live = t["live"]
    helpmask = live[a, :5] & ~t["c4"][a, :5]
    ct = live[a, 5:]
    link = g[a, i, :5]
    opp = g[a, :5, i]
    speed = np.linalg.norm(t["pos"][:, 2] - t["pos"][:, 1], axis=2)
    dist = t["distance"]
    hero = t["i"][a]
    rdy = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    fire = t["own"][:, :, 1].sum(2) > 0
    step = t["own"][:, :, 0].sum(2) > 0

    def sides(v):
        return np.c_[(v[a, :5] * helpmask).sum(1), (v[a, 5:] * ct).sum(1), v[a, i], v[a, c]]

    common = np.c_[
        np.ones(n),
        t["seconds"][a] / 100,
        hero < 5,
        hero == i,
        hero == c,
        t["size"][a],
        t["zone"][a],
        t["drawn"][a],
        sides(x[:, :, 5] / 100),
        sides(x[:, :, 7] / 5000),
        sides(rdy),
        sides(fire),
        sides(step),
        sides(speed.clip(max=94) / 94),
        sides(x[:, :, 14] > 0),
        sides(np.exp(-dist / 650)),
        t["other_site"][a, i] / 1000,
    ]

    def pack(v):
        return np.c_[v[u, c], (v * helpmask).max(1), (v * helpmask).sum(1)]

    def top(v):
        return np.c_[v[u, c], (v * helpmask).max(1)]

    static = np.column_stack(
        [
            pack(v)
            for v in (
                link[:, :, 0],
                link[:, :, 1],
                link[:, :, 2],
                link[:, :, 3],
                opp[:, :, 3],
                link[:, :, 4],
                opp[:, :, 4],
                link[:, :, 6],
                opp[:, :, 6],
                t["geom"][a, 0, i, :5, 3],
                t["geom"][a, 0, :5, i, 3],
            )
        ]
    )
    # Same exact head-to-head convention as projected sightlines.
    static = np.c_[common, static, np.column_stack([pack(lines[:, :, 0, 0, k]) for k in range(4)])]
    out = dict(state=common, static=static)
    target = roll(live)[a, :5]

    def reduce(w, k=1, wrong=False, independent=False):
        ct_prob = w[a, i]
        t_prob = w[a, :5]
        # For each CT position retain the likelihood of an open
        # line to each T and each side's ready-aim estimate.
        moments = np.einsum("njabh,njb->njah", lines, t_prob)
        clear = moments[:, :, :, k]
        attack = moments[:, :, :, 2]
        guard = moments[:, :, :, 3]
        if k == 0:
            attack = moments[:, :, :, 4]
            guard = moments[:, :, :, 5]

        def average(v):
            return np.einsum("na,nja->nj", ct_prob, v)

        marginal = np.column_stack([pack(average(v)) for v in (clear, attack, guard)])
        if wrong:
            clear, attack, guard = (v[u[:, None], target] for v in (clear, attack, guard))
        if independent:
            clear, attack, guard = (np.broadcast_to(average(v)[:, :, None], v.shape) for v in (clear, attack, guard))
        cp = ct_prob

        def mean(v):
            return (v * cp).sum(1)

        strike = attack[u, c]
        danger = clear[u, c]
        protect = (guard * helpmask[:, :, None]).max(1)
        return marginal, np.c_[
            mean(strike * (1 - protect)),
            mean(protect * danger),
            mean(danger * (1 - protect)),
            mean(protect),
            mean((attack * helpmask[:, :, None]).max(1)),
            mean(((guard - attack) * helpmask[:, :, None]).max(1)),
            mean((guard * helpmask[:, :, None]).sum(1) * (1 - danger)),
            top(average(guard * (1 - attack))),
            top(average(attack * (1 - guard))),
        ]

    for name, w in weights.items():
        marg, joint = reduce(w)
        out[name] = np.c_[static, marg, joint]
    w = weights["route"]
    out["marginal"] = np.c_[static, reduce(w)[0]]
    for name, kwargs in dict(wrong=dict(wrong=True), independent=dict(independent=True), no_smoke=dict(k=0)).items():
        marg, joint = reduce(w, **kwargs)
        out[name] = np.c_[static, marg, joint]
    return out


def competing(y, t, x, g, folds, out):
    """Exploratory mutually exclusive forecast per defender. First
    forecast when any exchange occurs, then its direction conditional
    on timing, both stages refit on outer training data only. Hold all
    clocks at inference. Neither early contact nor no event is dropped.
    The three directions are clean escort, CT and residual including ties.
    Two time bins 1..63, 64..384 ticks plus no timely contact.
    """
    any_hit = y["exchange"]
    late = any_hit & (t["lag"] >= 64)
    early = any_hit & ~late
    when = np.c_[early, late, ~any_hit].astype(float)
    direction = np.c_[y["escort"], y["entry"], ~(y["escort"] | y["entry"])].astype(float)

    def fit(name, z, mask):
        pred = ridge(x[name], z, mask, g, folds, 40, True)
        clipped = {key: q.clip(0.001, 1) for key, q in pred.items()}
        return {key: q / q.sum(1, keepdims=True) for key, q in clipped.items()}

    timing = {}
    roles = {}
    for name in ("static", "route", "flat", "walk"):
        timing[name] = fit(name, when, np.ones(len(g), bool))
        roles[name] = [fit(name, direction, s) for s in (early, late)]
    for split, p in out.items():
        for name, tm, dr in (
            ("joint", "route", "route"),
            ("reference", "static", "static"),
            ("time", "route", "static"),
            ("direction", "static", "route"),
            ("uniform", "flat", "flat"),
            ("travel", "walk", "walk"),
        ):
            event = timing[tm][split]
            who = np.stack([part[split] for part in roles[dr]], 1)
            edges = event[:, :2, None] * who
            mass = np.c_[edges.reshape(len(g), 6), event[:, 2]]
            np.testing.assert_allclose(mass.sum(1), 1)
            p[name] = dict(
                escort=edges[:, :, 0].sum(1),
                entry=edges[:, :, 1].sum(1),
                early=event[:, 0],
                delayed=event[:, 1],
                exchange=1 - event[:, 2],
                late=edges[:, 1, 0],
                joint=mass,
                conditional=who,
            )
    y["early"] = early
    y["delayed"] = late
    y["joint"] = np.c_[early[:, None] * direction, late[:, None] * direction, ~any_hit]
    y["conditional"] = direction


def breakdown(d, t, truth, out, rows):
    a, i = t["a"], t["i_ct"]
    r = t["r"][a]
    tick = t["tick"][a]
    which = truth["delayed"].astype(int)

    def loss(q, sel, label=0):
        if label == "conditional":
            q = q[np.arange(len(r)), which]
        delta = (q[sel] - truth[label][sel]) ** 2
        return delta.sum(1) if delta.ndim > 1 else delta

    for split, p in out.items():
        for label in ("joint", "escort", "entry", "exchange", "conditional", "late", "delayed"):
            if split != "strict" and label not in ("joint", "escort", "exchange", "conditional"):
                continue
            sel = truth["exchange"] if label == "conditional" else r >= 0
            ci = bootstrap(d, r[sel])
            for model, ref in (
                ("joint", "reference"),
                ("joint", "time"),
                ("joint", "direction"),
                ("joint", "route"),
                ("joint", "uniform"),
                ("joint", "travel"),
            ):
                if label not in p[ref]:
                    continue
                if label in ("conditional", "exchange", "delayed") and ref in ("time", "direction"):
                    continue
                if split != "strict" and ref not in ("reference", "time", "direction"):
                    continue
                err = loss(p[model][label], sel, label)
                base = loss(p[ref][label], sel, label)
                rows.append(
                    dict(
                        test="competing",
                        scope="given_exchange" if label == "conditional" else "all",
                        label=label,
                        model=model,
                        ref=ref,
                        split=split,
                        n=sel.sum(),
                        brier=err.mean(),
                        baseline=base.mean(),
                        **ci(base - err),
                    )
                )
        for name in ("joint", "reference"):
            for label, cut in (("exchange", 0.7), ("delayed", 0.45), ("escort", 0.25), ("late", 0.15)):
                q = p[name][label]
                ids = first(r, tick, q, q >= cut)
                if len(ids) < 10:
                    continue
                good = truth[label][ids]
                ok = ids[good]
                lag = t["lag"][ok]
                rows.append(
                    dict(
                        test="competing_call",
                        scope="all",
                        split=split,
                        model=name,
                        label=label,
                        threshold=cut,
                        n=len(ids),
                        hits=good.sum(),
                        false=(~good).sum(),
                        pred=q[ids].mean(),
                        rate=good.mean(),
                        rounds=len(np.unique(r)),
                        lead=np.median(lag) / 64 if len(lag) else None,
                        lead1=(lag >= 64).sum(),
                        saved=truth["save"][ok].sum(),
                        denied=truth["deny"][ok].sum(),
                        **bootstrap(d, r[ids])(good - q[ids]),
                    )
                )
                if split == "strict" and name == "joint" and label == "delayed":
                    for cat, mask in dict(
                        assist=truth["save"], intercept=truth["deny"], miss=~truth["exchange"]
                    ).items():
                        use = ids[mask[ids] & ((truth["delayed"][ids]) if cat != "miss" else True)]
                        for j in use[np.argsort(-q[use])][:1]:
                            k = a[j]
                            z = d.iloc[r[j]]
                            print(
                                cat,
                                r[j],
                                z["map"],
                                z["round"],
                                tick[j],
                                i[j] + 1,
                                "p",
                                round(q[j], 3),
                                "carrier",
                                t["slot"][k] + 1,
                                "source",
                                t["source_id"][j] + 1,
                                "target",
                                t["target_id"][j] + 1,
                                "lag",
                                t["lag"][j],
                                "ct_win",
                                truth["ct_win"][j],
                            )


def train(d, t, y, x):
    r = t["r"][t["a"]]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(group, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    out = {k: {} for k in folds}
    target = np.column_stack(list(y.values())).astype(float)
    for keys in folds.values():
        np.testing.assert_array_equal(sum(test.astype(int) for _, test in keys), np.ones(len(idx)))
    for name, X in x.items():
        assert np.isfinite(X).all()
        pred = ridge(X, target, r >= 0, g, folds, 40, True)
        for split, val in pred.items():
            out[split][name] = dict(zip(y, val.clip(0, 1).T, strict=True))
    competing(y, t, x, g, folds, out)
    return out


def score(d, t, truth, out, rows):
    a, i = t["a"], t["i_ct"]
    r = t["r"][a]
    g = t["geom"]
    visible = ((g[a, 1, i, :5, 3] > 0) | (g[a, 1, :5, i, 3] > 0)).any(1)
    smoke = ((g[a, 1, i, :5, 2] > 0) | (g[a, 1, :5, i, 2] > 0)).any(1)
    flash = (t["x"][a, 1, i, 14] > 0) | ((t["x"][a, 1, :5, 14] > 0) & t["live"][a, :5]).any(1)
    # Fix one first clock per round and retain all its candidate CTs.
    ids = first(r, t["tick"][a], np.zeros(len(r)), r >= 0)
    first_only = np.isin(a, a[ids])
    masks = dict(
        all=r >= 0, first=first_only, far=t["distance"][a, i] > 500, no_screen=~visible, smoke=smoke, flash=flash
    )
    for scope, sel in masks.items():
        if sel.sum() < 30:
            continue
        ci = bootstrap(d, r[sel])
        for split, p in out.items():
            if scope != "all" and split != "strict":
                continue
            for ref in (
                "state",
                "static",
                "flat",
                "other",
                "walk",
                "reverse",
                "lag",
                "independent",
                "wrong",
                "marginal",
                "no_smoke",
            ):
                if scope != "all" and ref not in ("static", "other", "reverse", "no_smoke"):
                    continue
                for label, q in truth.items():
                    if label not in p["route"]:
                        continue
                    if label != "escort" and (
                        split != "strict" or ref not in ("static", "flat", "other", "independent")
                    ):
                        continue
                    if scope != "all" and label not in ("escort", "entry", "late"):
                        continue
                    pred = p["route"][label][sel]
                    base = (p[ref][label][sel] - q[sel]) ** 2
                    loss = (pred - q[sel]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            test="forecast",
                            scope=scope,
                            label=label,
                            model="route",
                            ref=ref,
                            n=sel.sum(),
                            hits=q[sel].sum(),
                            rate=q[sel].mean(),
                            pred=pred.mean(),
                            brier=loss.mean(),
                            baseline=base.mean(),
                            **ci(base - loss),
                        )
                    )


def alerts(d, t, truth, out, y, delay, rows):
    a, i = t["a"], t["i_ct"]
    r = t["r"][a]
    tick = t["tick"][a]
    for split in ("strict", "teams"):
        p = out[split]
        for name in ("route", "static"):
            for label, cut in (("escort", 0.25), ("escort", 0.4), ("entry", 0.45), ("deny", 0.3), ("late", 0.15)):
                q = p[name][label]
                ids = first(r, tick, q, q >= cut)
                if len(ids) < 10:
                    continue
                ok = truth[label][ids]
                hits = ids[ok]
                dt = t["lag"][hits] / 64
                rows.append(
                    dict(
                        split=split,
                        test="first_call",
                        scope="all",
                        model=name,
                        label=label,
                        threshold=cut,
                        n=len(ids),
                        hits=ok.sum(),
                        rate=ok.mean(),
                        pred=q[ids].mean(),
                        false=(~ok).sum(),
                        rounds=len(np.unique(r)),
                        lead=np.median(dt) if len(dt) else None,
                        lead1=(dt >= 1).sum(),
                        t_wins=y["t_win"][a[hits]].sum(),
                        planted=y["plant"][a[hits]].sum(),
                        saved=truth["save"][hits].sum(),
                        denied=truth["deny"][hits].sum(),
                        **bootstrap(d, r[ids])(ok - q[ids]),
                    )
                )
                if split != "strict" or name != "route" or label not in ("escort", "entry") or cut == 0.4:
                    continue
                for yes in (True, False):
                    sel = ids[(ok == yes) & (t["lag"][ids] >= 64) & (t["lag"][ids] < 999)]
                    for j in sel[np.argsort(-(q[sel] - p["static"][label][sel]))[:2]]:
                        k = a[j]
                        z = d.iloc[r[j]]
                        print(
                            label,
                            yes,
                            r[j],
                            z["pair"],
                            z["map"],
                            z["round"],
                            "tick",
                            tick[j],
                            "CT",
                            i[j] + 1,
                            "carrier",
                            t["slot"][k] + 1,
                            "p",
                            round(q[j], 3),
                            "static",
                            round(p["static"][label][j], 3),
                            "src",
                            t["source_id"][j] + 1,
                            "dst",
                            t["target_id"][j] + 1,
                            "lag",
                            t["lag"][j],
                            "carrier hurt",
                            t["carrier_harm"][j],
                            "ct down",
                            t["ct_down"][j],
                            "plant",
                            delay[k] / 64,
                            "T win",
                            y["t_win"][k],
                            flush=True,
                        )


def match(d, t, truth, lines, w, out, rows):
    """Exploratory first opponent identity. Include the carrier in
    competition with every other surviving T. Train actor scores only
    in identifiable exchanges. Predict all candidate CT clocks. The
    same strict timing model sets any-event mass for all variants.
    Score a five-slot distribution plus none. A tie on the first tick
    goes to none and is retained in all-clock scoring.

    Actor regressions learn deviation from a uniform share, floored
    at .005 and normalized over the roster. Conditional alerts target
    the first T matched to a CT irrespective of damage direction.
    """
    a, i = t["a"], t["i_ct"]
    r = t["r"][a]
    tick = t["tick"][a]
    n = len(r)
    u = np.arange(n)
    alive = t["live"][a, :5]
    j = np.where(t["source_id"] == i, t["target_id"], t["source_id"])
    valid = (j >= 0) & (j < 5)
    assert alive[u[valid], j[valid]].all()
    uniform = alive / alive.sum(1)[:, None]
    seen = (t["geom"][a, 1, i, :5, 3] > 0) | (t["geom"][a, 1, :5, i, 3] > 0)
    y = j[:, None] == np.arange(5)
    label = y.astype(float) - uniform
    b, h = np.where(alive)
    z = t["x"][:, 1]
    pairs = a[b], i[b], h
    pairs_rev = a[b], h, i[b]
    g = t["geom"][:, 1]
    prior = t["geom"][:, 0]
    speed = np.linalg.norm(t["pos"][:, 2] - t["pos"][:, 1], axis=2)
    state = np.c_[
        np.ones(len(b)),
        h == t["slot"][a[b]],
        h == t["i"][a[b]],
        z[a[b], h, 5] / 100,
        z[a[b], h, 7] / 5000,
        z[a[b], h, 14] > 0,
        z[a[b], h, 9] > 0,
        speed[a[b], h] / 94,
        t["own"][a[b], h, :].sum(2),
        t["distance"][a[b], h] / 1000,
        np.abs(t["distance"][a[b], h] - t["distance"][a[b], i[b]]) / 1000,
        g[pairs][:, 0],
        g[pairs][:, 4],
        g[pairs_rev][:, 4],
        prior[pairs][:, 0],
    ]
    static = np.c_[
        state,
        g[pairs][:, 1:],
        g[pairs_rev][:, 1:],
        prior[pairs][:, 3:6],
        prior[pairs_rev][:, 3:6],
        lines[b, h, 0, 0, :4],
    ]
    designs = dict(state=state, static=static)
    shift = roll(t["live"])[a[b], h]
    for name in ("route", "flat", "reverse", "other", "walk"):
        weights = w[name]

        def projection(to, weights=weights):
            left = weights[a[b], i[b]]
            right = weights[a[b], to]
            edge = lines[b, to, :, :, :4]
            return np.c_[
                np.einsum("nabh,na,nb->nh", edge, left, right),
                np.einsum("nah,na->nh", edge[:, :, 0], left),
                np.einsum("nbh,nb->nh", edge[:, 0], right),
            ]

        designs[name] = np.c_[static, projection(h)]
        if name == "route":
            designs["wrong"] = np.c_[static, projection(shift)]

    # Exploratory competition control. With two surviving Ts the
    # swapped view is exactly the only alternative. Center each feature
    # within the eligible T roster so simple regression can use negative
    # evidence about a rival matching alternative.
    def centered(x):
        total = np.zeros((n, x.shape[1]))
        np.add.at(total, b, x)
        return np.c_[np.ones(len(b)), x - (total / alive.sum(1, keepdims=True))[b]]

    for name in ("static", "route", "wrong", "flat", "other"):
        designs["center_" + name] = centered(designs[name])
    for name in ("static", "route", "wrong"):
        designs["slow_" + name] = designs["center_" + name]
        designs["fast_" + name] = designs["center_" + name]

    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, group = np.unique(demo, return_index=True, return_inverse=True)
    folds = {key: list(partners(d, r[index], 0, "both", key == "strict")) for key in ("strict", "teams")}
    arena = d["map"].to_numpy()[r[index]]
    folds["maps"] = [(arena != m, arena == m) for m in np.unique(arena)]
    scores = {key: {} for key in folds}
    for name, x in designs.items():
        use = valid.copy()
        if name.startswith("slow_"):
            use &= truth["delayed"]
        if name.startswith("fast_"):
            use &= truth["early"]
        pred = ridge(x, label[b, h, None], use[b], group[b], folds, 35, True)
        for split, v in pred.items():
            p = uniform.copy()
            p[b, h] = np.maximum(0.005, p[b, h] + v[:, 0])
            scores[split][name] = p / p.sum(1)[:, None]
    for split, p in scores.items():
        event = out[split]["joint"]["exchange"]
        # Forecast an identifiable damage opponent in each window.
        # The timing model treats ambiguous contacts as events, so
        # their mass is not separately removed at prediction time.
        late = out[split]["joint"]["delayed"]
        fast = out[split]["joint"]["early"]
        mixed = {}
        for name in ("route", "static", "wrong"):
            mixed[name] = (fast[:, None] * p["fast_" + name] + late[:, None] * p["slow_" + name]) / event[:, None]
        p["mixed"] = mixed["route"]
        p["mixed_static"] = mixed["static"]
        p["mixed_wrong"] = mixed["wrong"]
        ci = bootstrap(d, r)
        for name, ref in (
            ("center_route", "route"),
            ("center_route", "center_static"),
            ("center_route", "center_wrong"),
            ("center_route", "center_flat"),
            ("center_route", "center_other"),
            ("mixed", "mixed_static"),
            ("mixed", "mixed_wrong"),
            ("mixed", "center_route"),
            ("slow_route", "slow_static"),
            ("slow_route", "slow_wrong"),
            ("slow_route", "center_route"),
        ):
            if split != "strict" and ref not in ("center_static", "mixed_static", "slow_static"):
                continue
            slow = name.startswith("slow")
            target = y & (truth["delayed"][:, None] if slow else True)
            wt = late if slow else event

            def loss(m, wt=wt, target=target, p=p):
                return ((p[m] * wt[:, None] - target) ** 2).sum(1) + (wt - target.any(1)) ** 2

            lhs = loss(name)
            rhs = loss(ref)
            rows.append(
                dict(
                    test="competition",
                    scope="all",
                    split=split,
                    label="late_identity" if slow else "identity",
                    model=name,
                    ref=ref,
                    n=len(r),
                    hits=target.sum(),
                    brier=lhs.mean(),
                    baseline=rhs.mean(),
                    **ci(rhs - lhs),
                )
            )

        # Hold probability of contact fixed across all choices.
        for scope, sel in dict(
            all=r >= 0, hidden=~seen.any(1), identified=valid, identified_late=valid & (t["lag"] >= 64)
        ).items():
            if split != "strict" and scope not in ("all", "identified"):
                continue
            ci = bootstrap(d, r[sel])
            mass = event if scope in ("all", "hidden") else np.ones(n)

            def error(q, mass=mass, sel=sel):
                loss = ((mass[:, None] * q - y) ** 2).sum(1) + (mass - valid) ** 2
                return loss[sel]

            for ref in ("state", "static", "flat", "wrong", "reverse", "other", "walk"):
                err = error(p["route"])
                base = error(p[ref])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="opponent",
                        label="identity",
                        model="route",
                        ref=ref,
                        n=sel.sum(),
                        hits=valid[sel].sum(),
                        brier=err.mean(),
                        baseline=base.mean(),
                        **ci(base - err),
                    )
                )
        for model in ("route", "static", "center_route", "mixed", "slow_route"):
            for label, mass, cut in (("identity", event, 0.5), ("late_identity", out[split]["joint"]["delayed"], 0.25)):
                if (model == "slow_route" and label == "identity") or (model == "mixed" and label == "late_identity"):
                    continue
                named = p[model].argmax(1)
                q = mass * p[model].max(1)
                ids = first(r, tick, q, q >= cut)
                if len(ids) < 10:
                    continue
                good = named[ids] == j[ids]
                if label == "late_identity":
                    good &= t["lag"][ids] >= 64
                ok = ids[good]
                dt = t["lag"][ok]
                rows.append(
                    dict(
                        test="named_call",
                        scope="first",
                        split=split,
                        label=label,
                        model=model,
                        threshold=cut,
                        n=len(ids),
                        hits=good.sum(),
                        false=(~good).sum(),
                        pred=q[ids].mean(),
                        rate=good.mean(),
                        lead=np.median(dt) / 64 if len(dt) else None,
                        lead1=(dt >= 64).sum(),
                        rounds=len(np.unique(r)),
                        saved=truth["save"][ok].sum(),
                        denied=truth["deny"][ok].sum(),
                        **bootstrap(d, r[ids])(good - q[ids]),
                    )
                )
                if split == "strict" and model in ("route", "slow_route") and label == "late_identity":
                    for event_name, mask in dict(escort=truth["save"], defender=truth["deny"]).items():
                        for k in ok[mask[ok]][:2]:
                            print(
                                event_name,
                                "pair",
                                r[k],
                                tick[k],
                                "CT",
                                i[k] + 1,
                                "T",
                                named[k] + 1,
                                "q",
                                round(q[k], 3),
                                "carrier",
                                t["slot"][a[k]] + 1,
                                "lag",
                                t["lag"][k],
                                "ct_win",
                                truth["ct_win"][k],
                            )


def consequences(d, t, truth, y, out, rows):
    """Retrospective split of fixed delayed calls only. Compare
    realized T wins to frozen direct T forecasts for these clocks.
    No realized outcome changes selection of the initial alerts.
    Actual class is downstream, so contrasts are not causal effects.
    """
    p = out["strict"]["joint"]
    a = t["a"]
    r = t["r"][a]
    now = t["tick"][a]
    score = p["delayed"]
    calls = first(r, now, score, score >= 0.45)
    groups = dict(
        escort=truth["escort"] & truth["delayed"],
        entry=truth["entry"] & truth["delayed"],
        other=truth["delayed"] & ~(truth["entry"] | truth["escort"]),
        early=truth["early"],
        none=~truth["exchange"],
    )
    np.testing.assert_array_equal(sum(mask.astype(int) for mask in groups.values()), np.ones(len(a)))
    for key, mask in groups.items():
        ids = calls[mask[calls]]
        target = y["t_win"][a[ids]]
        expected = 1 - out["strict"]["static"]["ct_win"][ids]
        rows.append(
            dict(
                split="strict",
                test="observed",
                scope=key,
                label="t_win",
                model="joint",
                threshold=0.45,
                n=len(ids),
                hits=target.sum(),
                rate=target.mean(),
                pred=expected.mean(),
                planted=y["plant"][a[ids]].sum(),
                saved=truth["save"][ids].sum(),
                denied=truth["deny"][ids].sum(),
                **bootstrap(d, r[ids])(target - expected),
            )
        )


def main():
    d, t, y, delay = setup()
    lines, w = simulate(d, t)
    truth = ground(t, y, delay)
    x = features(t, lines, w)
    out = train(d, t, truth, x)
    rows = []
    score(d, t, truth, out, rows)
    alerts(d, t, truth, out, y, delay, rows)
    breakdown(d, t, truth, out, rows)
    consequences(d, t, truth, y, out, rows)
    match(d, t, truth, lines, w, out, rows)
    pd.DataFrame(rows).to_csv(OUT / "zirconoliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

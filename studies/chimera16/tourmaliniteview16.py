"""Tourmalinite. Can the defense reinforce the likely C4 route in time?

Development-only spectator analysis at Quartz one-player leads 16 ticks
after the gun kill. Keep every preplant clock. Primary: strict held-team,
event and map Brier for a plant within 12s before any further T death.
Compare current directed approach to stationary access and control for
reassigning, reversing or lagging movement. No short-round filter.
Secondary labels: any such plant regardless of losses (plant), subsequent
T victory and the current leader winning. No player perception, intent,
communication or causal interpretation is assumed.

Only kill-tick inventory is used. Project a surviving carrier at their
current location. If unheld at kill, use the latest known release origin
up to the kill and add an estimated pickup delay. A handoff or pickup
during 250 ms can be missed. Unknown location leaves C4-specific inputs
at zero. No later plant location, kit pickup or future route is used.

Model travel time at 225 units/s using directed navigation, bounded
by Euclidean length. Compare CT arrivals with approach to either site,
including the last quarter and midpoint of a near-shortest path to it.
Test whether a second CT could rotate before both sites come under
pressure. The path is a geometric proxy. It does not model every doorway,
blocker, angle, utility or alternative and is never the observed path.
Trajectories at 48, 24 and zero ticks before the forecast approximate
short-run motion. "Now" projects one second of the latest 375 ms trend,
bounded by observed speed. "Past" uses the preceding 375 ms.
"Peer" cycles motions within each surviving side. "Reverse" negates
progress. All alternatives retain the same current positions.
Ridge refits (penalty 80) include the currently surviving roster,
economy, HP, time, firing, broad site access, motion and exposure.
Context adds C4 and deadline. Near adds reinforcement times at the
closer objective, Both includes the alternative site and Still adds
intercept pressure. Now adds the projected changes. Controls, pricing
and the CT role probe are exploratory. The role probe has penalty 40.
Missing historical samples imply zero progress on that span.
Role alerts measure sampled 175-unit progress from the pause.
A lead of 1s means first observed crossing after at least 64 ticks.
The CT peer control keeps own speed among baseline inputs and rotates
route changes between living CTs. Samples use the most recent shared
inventory at the kill and retain the site selected at the pause.
Deny means no plant within 12s anywhere, including early round ends.
CT wins and denied plants in role alerts count correct calls only.
Loss calls use time to plant or first T death among hits with events.

Strict excludes teams, event and map. Teams retains maps, maps excludes
the held map only. Series intervals fix held predictions. Gain reduces
Brier or is observed minus forecast for calls. First calls are earliest
threshold crossings per round, no selection using actual outcomes.
Tick rate 64. Slots are one-based in examples. Zero indicates absent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from gapradar16 import sites
from history16 import OUT, development
from pairpaths16 import graph
from quartzview16 import cohort
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit
from seleniteview16 import design, roll
from varisciteview16 import ridge


def data():
    d = development()[0]
    old, t, deaths = cohort(d)
    pre = ~(t["x"][:, 1, :, 13] > 0).any(1)
    idx = old["idx"][pre]
    t = {
        k: t[k][pre] for k in ("i", "j", "live", "side", "r", "tick", "size", "seconds", "friends", "geom", "own", "x")
    }
    r = t["r"]
    kills = np.c_[r, t["tick"] - 16, t["i"], t["j"]]
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        np.testing.assert_array_equal(f["kills"][idx], kills)
        item = f["fields"][idx]
    with np.load(OUT / "gentianvalue-events-local.npz") as f:
        np.testing.assert_array_equal(f["kills"][idx], kills)
        release = f["record"][idx]
    # Actor locations use the prefix only, identity at the original kill.
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append((f["ix"], f["x"][:, [0, 2, 5]]))
    order = np.concatenate([q for q, _ in parts]).argsort()[idx]
    x = np.concatenate([w for _, w in parts])[order]
    np.testing.assert_array_equal(t["x"][:, 1], x[:, -1])
    valid = x[..., 5] > 0
    t["history"] = valid & t["live"][:, None]
    print("missing", (t["live"][:, None] & ~valid).sum((0, 2)))
    # Missing historical samples leave zero progress on affected spans.
    x = np.where(valid[..., None], x, x[:, 2:3])
    c4, draw, zone, kit = item.transpose(2, 0, 1) & t["live"]
    assert not c4[:, 5:].any() and (c4.sum(1) <= 1).all()
    have = c4.any(1)
    set_down = ~have & (release[:, 0] > 0)
    assert (release[set_down, 1] <= kills[set_down, 1]).all()
    slot = c4.argmax(1)
    source = np.where(have[:, None], x[np.arange(len(x)), 2, slot, :3], release[:, 5:8])
    t.update(
        c4=c4,
        slot=slot,
        held=have,
        loose=set_down,
        known=have | set_down,
        drawn=(draw & c4).any(1),
        zone=(zone & c4).any(1),
        kits=kit.sum(1),
        source=source,
        pos=x[..., :3].astype(float),
    )
    print("windows, held, loose, unknown", len(r), have.sum(), set_down.sum(), (~t["known"]).sum())
    t["indices"] = idx
    return d, t, deaths


def labels(d, t, deaths):
    r = t["r"]
    future = np.full(len(d), np.inf)
    with np.load(OUT / "fuseclock-local.npz") as f:
        future[f["r"]] = f["tick"]
    delay = future[r] - t["tick"]
    assert (delay > 0).all()
    fall = np.full(len(r), np.inf)
    for k, j in enumerate(r):
        a, b = np.searchsorted(deaths[:, 0], [j, j + 1])
        events = deaths[a:b]
        mask = (events[:, 1] > t["tick"][k]) & (events[:, 3] >= 0) & (events[:, 3] < 5)
        if mask.any():
            fall[k] = events[mask, 1].min() - t["tick"][k]
    win = d.win.to_numpy()[r].astype(bool)
    plant = delay <= 12 * 64
    return dict(clean=plant & (delay < fall), plant=plant, t_win=win, leader=win == (t["i"] < 5)), delay, fall


def routes(d, t):
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    xyz = t["pos"]
    n = len(xyz)
    dist = np.zeros((n, 3, 10, 2))
    c4 = np.zeros((n, 2))
    reach = np.zeros((n, 3, 10))
    stops = np.zeros((n, 3, 10, 2, 2))
    fractions = np.zeros((n, 2, 2))
    for m, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        err, player = tree.query(xyz[ix])
        source = t["source"][ix]
        miss, start = tree.query(source)
        paths = dijkstra(adj).astype("f")

        def to(pos, node, ix=ix, paths=paths, player=player, err=err):
            direct = np.linalg.norm(xyz[ix] - pos[:, None, None, :], axis=3)
            via = paths[player, node[:, None, None]]
            reliable = (err < 180) & np.isfinite(via)
            return np.where(reliable, np.maximum(direct, via), direct)

        reach[ix] = to(source, start)
        for s, ids in enumerate(sites(m, tree.data, info["de_" + m])):
            targets = cKDTree(tree.data[ids])
            shortest = paths[:, ids].min(1)
            line = targets.query(xyz[ix])[0]
            route = shortest[player]
            dist[ix, :, :, s] = np.where((err < 180) & np.isfinite(route), np.maximum(line, route), line)
            norm = targets.query(source)[0]
            valid = (miss < 180) & np.isfinite(shortest[start])
            c4[ix, s] = np.where(valid, np.maximum(norm, shortest[start]), norm)
            # Nodes nearest 50% and 75% progress on a minimum-length
            # directed path. Penalize excess travel before fraction error.
            legs = paths[start].astype(float)
            total = legs + shortest[None, :]
            for k, share in enumerate((0.5, 0.75)):
                target = share * c4[ix, s, None]
                node = (8 * total + np.abs(legs - target)).argmin(1)
                node = np.where(valid, node, start)
                val = to(tree.data[node], node)
                stops[ix, :, :, s, k] = np.where(valid[:, None, None], val, dist[ix, :, :, s])
                length = legs[np.arange(len(ix)), node]
                fractions[ix, s, k] = np.where(valid, length, c4[ix, s])
    return dist, c4, reach, stops, fractions


def geometry(t, bank):
    dist, c4, reach, stops, legs = bank
    u = np.arange(len(dist))
    x = t["x"][:, 1]
    live = t["live"]
    known = t["known"]
    holder = t["c4"]
    slot = t["slot"]
    sign = np.where(t["i"] < 5, 1.0, -1.0)
    pressure = np.exp(-dist[:, 2] / 850) * live[:, :, None]
    base, _, _ = design(t, pressure)
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    move = np.linalg.norm(np.diff(t["pos"], axis=1), axis=3)
    valid = t["history"][:, 1:] & t["history"][:, :-1]
    speed = (move / 0.375).clip(0, 250) * valid
    blast = t["own"][:, :, 1].sum(2) > 0
    ct = live & (np.arange(10) >= 5)
    attack = live & ~ct
    escort = attack & ~holder

    def side(w):
        return np.c_[(w * attack).sum(1), (w * ct).sum(1)]

    def minimum(w, m):
        return np.where(m, w, 99).min(1)

    def first_two(w, m):
        return np.sort(np.where(m, w, 99), axis=1)[:, :2]

    scale = 225.0
    # No carrier ID inferred after a drop. Freeze observed release.
    pickup = minimum(reach[:, 2] / scale, attack) * t["loose"]
    order = c4.argsort(1, kind="stable")
    cost = np.take_along_axis(c4, order, axis=1) / scale
    clock = 115 - t["seconds"]
    present = cost[:, 0] + pickup
    danger = t["geom"][:, 1, :, :, 6]
    incoming = (danger * ((np.arange(10) // 5)[:, None] != (np.arange(10) // 5)[None, :])).max(1)
    stock = np.column_stack([side(w) for w in (live, hp, gear, blast, speed[:, 1] / 250, incoming)])
    radio = np.c_[
        t["held"],
        t["drawn"],
        t["zone"],
        t["kits"],
        t["loose"],
        t["held"] * hp[u, slot],
        t["held"] * incoming[u, slot],
        t["held"] * blast[u, slot],
        (present / 10) * known,
        np.exp(-present / 4) * known,
        expit((clock - present - 3.2) / 2) * known,
        (pickup / 6).clip(max=2),
        np.exp(-minimum(reach[:, 2], ct) / 550) * known,
        np.exp(-cost[:, 1] / 5) * known,
    ]
    # Fully static, phase-aware control including aggregate motions and
    # each side's health, resources, incoming risk, firing and contact.
    material = np.c_[base["access"], stock]
    context = np.c_[material, radio, radio * sign[:, None]]

    def pair_order(w):
        return np.take_along_axis(w, np.broadcast_to(order[:, None, :], w.shape), axis=2)

    # All travel deltas in seconds, clipped to the player's own speed.
    def progress(data, span):
        speed_limit = speed[:, span].reshape(*speed[:, span].shape, *([1] * (data.ndim - 3)))
        delta = (data[:, span] - data[:, span + 1]) / 0.375
        return np.clip(delta, -speed_limit, speed_limit) / scale

    # Joint occupancy at the two hypothetical arrivals.
    # Compare elapsed time to plant without assuming no enemy resistance.
    cycle = roll(live)

    def project(w, mode):
        if mode == "still":
            return np.zeros_like(w[:, 2])
        delta = progress(w, int(mode != "past"))
        if mode == "peer":
            delta = delta[u[:, None], cycle]
        if mode == "reverse":
            delta = -delta
        if mode == "ct_peer":
            dims = ct.reshape(*ct.shape, *([1] * (delta.ndim - 2)))
            delta = np.where(dims, delta[u[:, None], cycle], delta)
        if mode == "t_only":
            dims = attack.reshape(*attack.shape, *([1] * (delta.ndim - 2)))
            delta = np.where(dims, delta, 0)
        return delta

    def summarize(mode):
        shift = project(dist, "still" if mode in ("ct_wrong_site", "t_wrong_site") else mode)
        route = pair_order((dist[:, 2] / scale - shift).clip(min=0))
        to_drop = (reach[:, 2] / scale - project(reach, mode)).clip(min=0)
        delay = minimum(to_drop, attack) * t["loose"]
        advance = pair_order(shift)[u, slot] * t["held"][:, None]
        at = delay[:, None] + (cost - advance).clip(min=0)
        stage = (stops[:, 2] / scale - project(stops, mode)).clip(min=0)
        stage = stage[u, :, order[:, 0], :]
        interval = legs[u, order[:, 0]] / scale
        deadline = delay[:, None] + (interval - advance[:, :1]).clip(min=0)
        current = []
        barriers = []
        ct_arrival = []
        for site in (0, 1):
            eta = route[:, :, site]
            # Static negative controls preserve carrier arrival time
            # and the other side's distances to the selected site.
            if mode == "ct_wrong_site":
                eta = np.where(ct, route[:, :, 1 - site], eta)
            if mode == "t_wrong_site":
                eta = np.where(escort, route[:, :, 1 - site], eta)
            end = at[:, site]
            margin = (eta - end[:, None]).clip(-12, 12)
            tg = first_two(eta, escort)
            cg = first_two(eta, ct)
            ct_arrival.append(cg[:, 0])
            pre = expit(-margin)
            by_plant = expit(3.2 - margin)
            own = (pre * escort).sum(1)
            defn = (pre * ct).sum(1)
            net = own - defn
            fields = np.c_[
                np.exp(-end / 4),
                expit((8.8 - end) / 2),
                expit((clock - 3.2 - end) / 2),
                net,
                defn,
                (by_plant * ct).sum(1),
                expit(end - cg[:, 0]),
                expit(end + 3.2 - cg[:, 1]),
                expit(end - tg[:, 0]),
                expit(cg[:, 0] - tg[:, 0]),
                np.exp(-cg[:, 0] / 4),
                np.exp(-tg[:, 0] / 4),
                (pre * hp * escort).sum(1) - (pre * hp * ct).sum(1),
            ]
            current.append(fields)
        for i in (0, 1):
            eta = stage[:, :, i]
            horizon = deadline[:, i]
            safe = expit(horizon[:, None] - eta)
            defenders = first_two(eta, ct)
            ally = minimum(eta, escort)
            barriers.append(
                np.c_[
                    expit(horizon - defenders[:, 0]),
                    expit(horizon + 1 - defenders[:, 1]),
                    expit(horizon - ally),
                    expit(ally - defenders[:, 0]),
                    (safe * escort).sum(1) - (safe * ct).sum(1),
                ]
            )
        ca, cb = ct_arrival
        # A single CT may be closest to both sites. Compare splitting
        # duties across two different CTs to independent best access.
        timing = np.where(ct[:, :, None], route - at[:, None, :], 99.0)
        separate = ~np.eye(10, dtype=bool)
        spread = np.where(separate, np.maximum(timing[:, :, None, 0], timing[:, None, :, 1]), 99.0).min((1, 2))
        split = np.c_[
            expit(ca - at[:, 0]),
            expit(cb - at[:, 1]),
            expit(spread),
            expit(spread - 3.2),
            expit(cb - ca),
            expit(cb - ca - (at[:, 1] - at[:, 0])),
            expit(clock - at[:, 1] - 3.2),
            np.exp(-at[:, 1] / 4) * expit(cb - at[:, 1]),
        ]
        return [w * known[:, None] for w in (*current, split, np.column_stack(barriers))]

    still = summarize("still")

    def signed(w):
        return np.c_[w, w * sign[:, None]]

    near = np.c_[context, signed(still[0])]
    both = np.c_[near, signed(np.column_stack(still[1:3]))]
    control = np.c_[both, signed(still[-1])]
    models = dict(material=material, context=context, near=near, both=both, still=control)
    for name in ("ct_wrong_site", "t_wrong_site"):
        models[name] = np.c_[context, signed(summarize(name)[0])]
    models["deadline"] = np.c_[context, signed(still[0][:, :3])]
    for mode in ("now", "reverse", "past", "peer", "ct_peer", "t_only"):
        diff = [new - old for new, old in zip(summarize(mode), still, strict=True)]
        effect = signed(np.column_stack(diff))
        models[mode] = np.c_[control, effect]
        if mode == "now":
            models["race"] = np.c_[control, signed(diff[0])]
            models["split"] = np.c_[control, signed(np.column_stack(diff[:3]))]
            t["movement"] = diff[0][:, 3]
    return models


def train(d, t, y, models):
    r = t["r"]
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
    for name, X in models.items():
        assert np.isfinite(X).all()
        pred = ridge(X, target, r >= 0, g, folds, 80, True)
        for split, val in pred.items():
            out[split][name] = dict(zip(y, val.clip(0, 1).T, strict=True))
    return out


def score(d, t, y, out, rows):
    r = t["r"]
    firsts = first(r, t["tick"], np.zeros(len(r)), r >= 0)
    masks = dict(
        all=r >= 0,
        first=np.isin(np.arange(len(r)), firsts),
        held=t["held"],
        ground=t["loose"],
        late=t["seconds"] >= 75,
        active=np.abs(t["movement"]) >= 0.25,
    )
    for scope, sel in masks.items():
        if sel.sum() < 20:
            continue
        ci = bootstrap(d, r[sel])
        for split, p in out.items():
            if scope != "all" and split != "strict":
                continue
            for name, ref in [
                ("now", "still"),
                ("now", "peer"),
                ("now", "past"),
                ("now", "reverse"),
                ("now", "ct_peer"),
                ("now", "t_only"),
                ("now", "race"),
                ("now", "split"),
                ("now", "context"),
                ("context", "material"),
                ("near", "context"),
                ("near", "deadline"),
                ("near", "ct_wrong_site"),
                ("near", "t_wrong_site"),
                ("both", "near"),
                ("still", "both"),
            ]:
                if scope != "all" and (name, ref) not in (("now", "still"), ("now", "peer"), ("now", "context")):
                    continue
                for label, truth in y.items():
                    if scope != "all" and label not in ("clean", "leader"):
                        continue
                    q = p[name][label][sel]
                    base = (p[ref][label][sel] - truth[sel]) ** 2
                    loss = (q - truth[sel]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            test="refit",
                            scope=scope,
                            model=name,
                            ref=ref,
                            label=label,
                            n=sel.sum(),
                            hits=truth[sel].sum(),
                            rate=truth[sel].mean(),
                            pred=q.mean(),
                            brier=loss.mean(),
                            baseline=base.mean(),
                            **ci(base - loss),
                        )
                    )


def alerts(d, t, y, out, delay, fall, rows):
    r = t["r"]
    for split in ("strict", "teams"):
        p = out[split]
        for name in ("context", "still", "now", "peer"):
            for label, threshold in (("clean", 0.35), ("clean", 0.50), ("plant", 0.5), ("loss", 0.45)):
                if label == "loss":
                    truth = ~y["leader"]
                    q = 1 - p[name]["leader"]
                    dt = np.minimum(delay, fall)
                else:
                    truth = y[label]
                    q = p[name][label]
                    dt = delay
                ids = first(r, t["tick"], q, q >= threshold)
                if len(ids) < 10:
                    continue
                ok = truth[ids]
                yes = ids[ok]
                lead = dt[yes]
                lead = lead[np.isfinite(lead)]
                rows.append(
                    dict(
                        split=split,
                        scope="first",
                        test="call",
                        label=label,
                        model=name,
                        threshold=threshold,
                        n=len(ids),
                        hits=ok.sum(),
                        rate=ok.mean(),
                        pred=q[ids].mean(),
                        false=(~ok).sum(),
                        rounds=len(np.unique(r)),
                        timed=len(lead),
                        lead=np.median(lead) / 64 if len(lead) else None,
                        lead1=(lead >= 64).sum(),
                        lost=(~y["leader"][yes]).sum(),
                        t_wins=y["t_win"][yes].sum(),
                        **bootstrap(d, r[ids])(ok - q[ids]),
                    )
                )
                if split != "strict" or name != "now" or threshold != 0.5 or label != "clean":
                    continue
                for flag in (True, False):
                    pick = ids[(ok == flag) & (np.minimum(delay[ids], fall[ids]) >= 64)]
                    for k in pick[np.argsort(-(q[pick] - p["still"][label][pick]))[:2]]:
                        z = d.iloc[r[k]]
                        print(
                            "call",
                            flag,
                            int(r[k]),
                            z["pair"],
                            z["map"],
                            z["round"],
                            "tick",
                            t["tick"][k],
                            "carrier at kill",
                            int(t["slot"][k] + 1) if t["held"][k] else 0,
                            "lead slot",
                            t["i"][k] + 1,
                            "p",
                            round(q[k], 3),
                            "still",
                            round(p["still"][label][k], 3),
                            "plant",
                            delay[k] / 64,
                            "T loss",
                            fall[k] / 64,
                            "T win",
                            y["t_win"][k],
                            flush=True,
                        )


def reinforcements(d, t, y, bank, rows):
    """Exploratory role probe after the primary forecast. Which CT
    outside 500 but within 2200 directed units will reduce distance
    to the nearer C4 site by 175 and stay alive at +112 ticks?
    Absent end frames and ended rounds are negatives. The chosen
    destination is fixed at the pause. Denied counts this approach
    together with no plant anywhere within 12s, regardless of cause.
    """
    from grovegrid16 import routes as nav

    future = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            future.append((f["ix"], f["x"][:, 6:]))
    order = np.concatenate([q for q, _ in future]).argsort()[t["indices"]]
    poses = np.concatenate([a for _, a in future])[order]
    end = poses[:, -1]
    assert poses.shape[1] == 14
    n = len(end)
    u = np.arange(n)
    r = t["r"]
    dist, c4 = bank[:2]
    focus = c4.argmin(1)
    current = dist[u, :, :, focus]
    trace = nav(d, r, poses)[u, :, :, focus]
    at = trace[:, -1]
    live = t["live"]
    mask = live & (np.arange(10) >= 5) & t["known"][:, None] & (current[:, 2] > 500) & (current[:, 2] <= 2200)
    a, i = np.where(mask)
    gained = current[a, 2, i] - at[a, i]
    change = (end[a, i, 5] > 0) & (gained >= 175)
    # Future samples used only for labels: the first sampled crossing
    # in the next 14 eighth-seconds, retaining false starts as misses.
    active = poses[a, :, i, 5] > 0
    crossed = (current[a, 2, i, None] - trace[a, :, i] >= 175) & active
    arrival = np.where(crossed, 8 * np.arange(1, 15), 999).min(1)
    assert np.all((arrival[change] <= 112) & (arrival[change] > 0))
    displacement = np.linalg.norm(end[a, i, :3] - t["pos"][a, 2, i], axis=1)
    robust = change & (displacement >= 150)
    truth = dict(
        close=change,
        deny=change & ~y["plant"][a],
        convert=change & ~y["t_win"][a],
        ct=~y["t_win"][a],
        late=change & (arrival >= 64),
        robust=robust,
    )
    x = t["x"][:, 1]
    g = t["geom"][:, 1]
    front = (current[:, 2, None, :] < current[:, 2, :, None]) & live[:, None, :]
    t_near = front[:, :, :5].sum(2)
    ct_near = front[:, :, 5:].sum(2)
    base = np.c_[
        np.ones(len(a)),
        t["seconds"][a] / 100,
        t["size"][a],
        t["i"][a] < 5,
        t["i"][a] == i,
        x[a, i, 5] / 100,
        x[a, i, 7] / 5000,
        x[a, i, 14] > 0,
        t["own"][a, i, 1].sum(1),
        t["own"][a, i, 0].sum(1),
        t["held"][a],
        t["zone"][a],
        c4.min(1)[a] / 1200,
        t_near[a, i],
        ct_near[a, i],
        current[a, 2, i] / 1000,
        dist[a, 2, i, 1 - focus[a]] / 1000,
        g[a, i, :5, 3].sum(1),
        g[a, :5, i, 3].sum(1),
        g[a, :5, i, 6].max(1),
    ]
    velocity = []
    for k in (0, 1):
        step = t["pos"][:, k + 1] - t["pos"][:, k]
        speed = np.linalg.norm(step, axis=2).clip(max=94)
        usable = t["history"][:, k + 1] & t["history"][:, k]
        raw = current[:, k] - current[:, k + 1]
        rate = raw.clip(-speed, speed) * usable / 94
        other = dist[u, k, :, 1 - focus] - dist[u, k + 1, :, 1 - focus]
        cross = other.clip(-speed, speed) * usable / 94
        velocity.append(np.stack([rate, cross, rate * (ct_near == 0), np.maximum(rate, 0)], 2))
        base = np.c_[base, speed[a, i] / 94, usable[a, i]]
    early, recent = velocity
    peer = roll(live)[a, i]
    team = np.c_[base, recent[a, 5:].sum(1), recent[a, :5].sum(1)]
    features = dict(
        base=base,
        team=team,
        actual=np.c_[team, recent[a, i]],
        past=np.c_[team, early[a, i]],
        wrong=np.c_[team, recent[a, peer]],
        other_site=np.c_[team, recent[a, i, 1], np.maximum(0, recent[a, i, 1])],
    )
    trial = d.groupby(["series", "demo"]).ngroup().to_numpy()[r[a]]
    _, idx, gp = np.unique(trial, return_index=True, return_inverse=True)
    splits = dict(
        strict=list(partners(d, r[a[idx]], 0, "both", True)), teams=list(partners(d, r[a[idx]], 0, "both", False))
    )
    scores = {
        m: ridge(v, np.column_stack(list(truth.values())).astype(float), a >= 0, gp, splits, 40, True)
        for m, v in features.items()
    }
    for split in splits:
        for scope, sel in dict(
            eligible=a >= 0,
            multiple=mask.sum(1)[a] >= 2,
            slow=speed[a, i] < 25,
            moving=speed[a, i] >= 25,
            held=t["held"][a],
        ).items():
            ci = bootstrap(d, r[a[sel]])
            for key, pr in enumerate(truth):
                if scope != "eligible" and pr != "close":
                    continue
                for ref in ("base", "team", "past", "wrong", "other_site"):
                    if scope in ("slow", "moving", "held") and (split != "strict" or ref not in ("team", "past")):
                        continue
                    if pr != "close" and ref not in ("team", "past", "wrong"):
                        continue
                    target = truth[pr][sel]
                    prob = scores["actual"][split][sel, key].clip(0, 1)
                    loss = (prob - target) ** 2
                    baseline = (scores[ref][split][sel, key].clip(0, 1) - target) ** 2
                    rows.append(
                        dict(
                            test="rotate",
                            scope=scope,
                            split=split,
                            model="actual",
                            ref=ref,
                            label=pr,
                            n=sel.sum(),
                            hits=target.sum(),
                            pred=prob.mean(),
                            rate=target.mean(),
                            brier=loss.mean(),
                            baseline=baseline.mean(),
                            **ci(baseline - loss),
                        )
                    )
        # Rank at all eligible clocks with at least two candidate CTs
        # regardless of future outcomes. Count none as a missed call.
        contest = mask.sum(1) >= 2

        def best(name, split=split, contest=contest):
            p = np.full(mask.shape, -1.0)
            p[a, i] = scores[name][split][:, 0].clip(0, 1)
            ids = np.full(mask.shape, -1, int)
            ids[a, i] = np.arange(len(a))
            pick = ids[u, p.argmax(1)][contest]
            assert (pick >= 0).all()
            return pick

        choice = best("actual")
        for ref in ("team", "past", "wrong"):
            alt = best(ref)
            ok = change[choice]
            rows.append(
                dict(
                    test="role",
                    scope="multiple",
                    split=split,
                    model="actual",
                    ref=ref,
                    label="close",
                    n=len(choice),
                    hits=ok.sum(),
                    rate=ok.mean(),
                    baseline=change[alt].mean(),
                    changed=(choice != alt).sum(),
                    **bootstrap(d, r[contest])(ok.astype(float) - change[alt]),
                )
            )
        for name in ("actual", "team"):
            prob = scores[name][split][:, 0].clip(0, 1)
            for threshold in (0.45, 0.60):
                ids = first(r[a], t["tick"][a], prob, prob >= threshold)
                if len(ids) < 20:
                    continue
                ok = change[ids]
                rows.append(
                    dict(
                        test="rotate_call",
                        scope="first",
                        split=split,
                        model=name,
                        label="close",
                        n=len(ids),
                        threshold=threshold,
                        hits=ok.sum(),
                        false=(~ok).sum(),
                        rounds=len(np.unique(r[a])),
                        rate=ok.mean(),
                        pred=prob[ids].mean(),
                        ct_wins=truth["convert"][ids].sum(),
                        denied=truth["deny"][ids].sum(),
                        lead=np.median(arrival[ids[ok]]) / 64 if ok.any() else None,
                        lead1=truth["late"][ids].sum(),
                        displaced=robust[ids].sum(),
                        **bootstrap(d, r[a[ids]])(ok - prob[ids]),
                    )
                )
                if split == "strict" and name == "actual":
                    for rival in ("team", "wrong", "past"):
                        alt = scores[rival][split][:, 0].clip(0, 1)
                        # Freeze called clocks, let each reference choose
                        # its own CT at that clock, rank all eligibles.
                        rivals = np.array([np.where(a == a[q])[0][np.argmax(alt[a == a[q]])] for q in ids])
                        other = change[rivals]
                        rows.append(
                            dict(
                                test="role",
                                scope="called",
                                split=split,
                                model=name,
                                ref=rival,
                                label="close",
                                n=len(ids),
                                threshold=threshold,
                                hits=ok.sum(),
                                rate=ok.mean(),
                                baseline=other.mean(),
                                changed=(rivals != ids).sum(),
                                **bootstrap(d, r[a[ids]])(ok.astype(float) - other),
                            )
                        )
                if split == "strict" and name == "actual" and threshold == 0.60:
                    for flag in (True, False):
                        for q in ids[(ok == flag) & (arrival[ids] >= 64) & active[ids, -1]][:2]:
                            k = a[q]
                            z = d.iloc[r[k]]
                            print(
                                "CT",
                                flag,
                                r[k],
                                z["pair"],
                                z["map"],
                                z["round"],
                                t["tick"][k],
                                i[q] + 1,
                                round(prob[q], 3),
                                round(current[k, 2, i[q]]),
                                round(at[k, i[q]]),
                                "first_tick",
                                arrival[q],
                                "displacement",
                                round(displacement[q]),
                                "alive",
                                end[k, i[q], 5] > 0,
                                "plant",
                                y["plant"][k],
                                "ct_win",
                                not y["t_win"][k],
                            )


def pricing(d, t, y, out, rows):
    """Exploratory transfer only. Price the change in held clean-plant
    probability at a fixed +20 percentage points to T. Material is the
    common baseline for both scores. No model is trained on held scores.
    The unqualified plant control measures whether absence of a T loss
    adds association beyond plant likelihood alone.
    """
    r = t["r"]
    sign = np.where(t["i"] < 5, 1.0, -1.0)
    for split, p in out.items():
        base = p["material"]
        q = dict(material=base["leader"], direct=p["now"]["leader"])
        for name in ("now", "still", "near", "ct_wrong_site", "context"):
            q[name] = (base["leader"] + 0.20 * sign * (p[name]["clean"] - base["clean"])).clip(0, 1)
        q["any_plant"] = (base["leader"] + 0.20 * sign * (p["now"]["plant"] - base["plant"])).clip(0, 1)
        for scope, ids in dict(all=np.arange(len(r)), first=first(r, t["tick"], np.zeros(len(r)), r >= 0)).items():
            if scope != "all" and split != "strict":
                continue
            ci = bootstrap(d, r[ids])
            for ref in ("material", "direct", "context", "still", "ct_wrong_site", "any_plant"):
                observed = y["leader"][ids]
                err = (q["now"][ids] - observed) ** 2
                prior = (q[ref][ids] - observed) ** 2
                rows.append(
                    dict(
                        test="pricing",
                        label="leader",
                        scope=scope,
                        split=split,
                        model="now",
                        ref=ref,
                        n=len(ids),
                        hits=observed.sum(),
                        rate=observed.mean(),
                        pred=q["now"][ids].mean(),
                        brier=err.mean(),
                        baseline=prior.mean(),
                        **ci(prior - err),
                    )
                )


def main():
    d, t, e = data()
    y, delay, fall = labels(d, t, e)
    bank = routes(d, t)
    models = geometry(t, bank)
    out = train(d, t, y, models)
    rows = []
    score(d, t, y, out, rows)
    pricing(d, t, y, out, rows)
    alerts(d, t, y, out, delay, fall, rows)
    reinforcements(d, t, y, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "tourmaliniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

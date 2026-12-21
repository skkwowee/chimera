"""Defenders' movement after a CT is shot near an objective. Development only.

At each regular preplant clock, use the latest unique T firearm kill of a
CT 1.5 to 4 seconds ago. For comparison take a surviving CT hit when no CT
died over the last 4s. Require at least one surviving CT other than that
victim at this clock. Keep later deaths, trades and round endings after the
cutoff. This is a survivor study and an observational comparison. A
nonlethal hit is not a randomized substitute for a teammate's death.

Define the target as the nearer site by static route from the victim's
last half-second sample strictly before the event. Never use the eventual
plant location for selection. The post interval starts at the first sample
on or after the event and lasts one second. End the matched pre interval
at the last prior sample. Early ends a second before that. Use only poses
through the forecast. All tasks hold out both teams, event and map.

Near means the CT victim's pre-event route is at most 900 units.
Remote helpers exceed 900 then. Direct progress projects movement on
the pre-event bearing to site center. Advance in the one-second
comparison requires 100 units of travel and route gain plus 120 more
gain than to the alternative site. Compare each change against the
earlier trend and against survivable hits. Weighted gaps use overlap
weights from held pre-event death probabilities. Remote_local gives
one vote per qualifying death and compares distant to nearer survivors.
Selection requires surviving through the forecast. Positions and timing
limit possible progress and these contrasts cannot identify causality.
A step uses the shooter's latest step in the event's half-second bin and
a radius test. Possible sight accounts for walls, facing, smoke and flash.
There is no record of hearing or attention.

Move5 predicts the named CT's observed surviving advance by five seconds,
using commitgrid's 300 travel and route threshold and 350 differential.
No later sample including an early end counts as no advance. Plant15
predicts a plant nearest the chosen site within 15 seconds. Ct_win is
the round outcome. Race adds a 500-unit CT perimeter count, potential
sight of the carrier, C4 proximity, and CT travel estimates relative to
a C4 arrival budget capped at 15 seconds. Rush adjusts for movement.
Other_sight cycles the live carrier identity in the sight feature only.
Wrong cycles action within surviving nonvictim CTs, retaining sole CTs.

Model comparisons give Brier reductions with series intervals conditional
on the fitted models. Call rows use the first cutoff reaching the threshold
per round, naming the highest-scored teammate for Move5. Calls report
observed minus predicted frequencies. Outside requires a live carrier
outside both plant zones. Distant further requires 400 route units left.
Eligible_positive counts rounds with at least one qualifying plant outcome,
which need not be at the first alert. No eventual plant selects a call.
These estimates are exploratory and intervals are pointwise.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from exactbridge16 import partners
from gapfresh16 import rotate
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from pressmove16 import centers
from rotateroute16 import bootstrap
from scipy.spatial import cKDTree


def event_rows(d, h, g):
    base = g["r"]
    start = np.zeros(len(d), int)
    plant = np.full((len(d), 4), np.nan)
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        key = f"{s}_{m}"
        no = d["round"].to_numpy(int)[ix] - 1
        start[ix] = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][no, 0]
        plant[ix] = np.load(DEST / "clock_local" / (key + ".npy"))[no]
    now = d.seconds.to_numpy(int) * 64 + start
    log = np.load(OUT / "popfire-local.npz")["events"]
    key = d.groupby(["series", "demo", "round"]).seconds.transform(lambda a: a.index.min()).to_numpy()
    rows = []
    for q, r in enumerate(base):
        left, right = np.searchsorted(log[:, 0], [key[r], key[r] + 1])
        _, t, i, j, gun, kind, hp = log[left:right].T
        lag = now[r] - t
        valid = (lag >= 96) & (lag < 256) & (gun == 1) & (i >= 0) & (i < 5) & (j >= 5)
        fatal = valid & (kind == 1)
        if fatal.any():
            a = np.flatnonzero(fatal)
            dead = 1
        else:
            if ((lag >= 0) & (lag < 256) & (kind == 1) & (j >= 5)).any():
                continue
            a = np.flatnonzero(valid & (kind == 0) & (hp > 0))
            dead = 0
        if not len(a):
            continue
        w = a[-1]
        if len(a) > 1 and lag[a[-2]] == lag[w]:
            continue
        helper = g["live"][q, 5:] & (np.arange(5, 10) != j[w])
        if not helper.any():
            continue
        assert bool(g["live"][q, j[w]]) != bool(dead)
        rows.append((q, i[w], j[w], lag[w], dead))
    index, k, v, age, dead = np.array(rows).T
    r = base[index]
    f = 16 - age // 32
    assert (f >= 9).all() and (f + 2 <= 16).all()
    assert (h[r, f - 1, v, 5] > 0).all() and (h[r, f - 1, k, 5] > 0).all()
    assert ((h[r, f, v, 5] == 0) == dead).all()
    print("CT losses / surviving hits", dead.sum(), len(dead) - dead.sum(), flush=True)
    later = (plant[r, 0] - d.seconds.to_numpy(int)[r] * 64) / 64
    assert (later[np.isfinite(later)] > 0).all()
    return dict(
        index=index, r=r, k=k, v=v, age=age, f=f, dead=dead.astype(bool), key=key[r], delay=later, plant=plant[r, 1:]
    )


def geometry(d, h, z):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    r, f, v = z["r"], z["f"], z["v"]
    n = len(r)
    # Earlier, pre and post one-second intervals.
    frames = f[:, None] + np.array([-5, -3, -1, 0, 2])
    p = h[r[:, None], frames]
    dist = np.zeros((n, 2, 5, 10, 2), "f")
    nav = np.zeros(dist.shape[:-1], bool)
    targets = np.full(n, -1)
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        planted = ix[np.isfinite(z["delay"][ix])]
        check = []
        for s, ids in enumerate(sites(m, tree.data, meta["de_" + m])):
            length, good = routes(tree, adj, ids, p[ix, :, :, :3])
            dist[ix, s] = length
            nav[ix, s] = good
            # Used only for labels after cutoff.
            check.append(cKDTree(tree.data[ids]).query(z["plant"][planted])[0])
        targets[planted] = np.argmin(check, axis=0)
    a = np.arange(n)
    victim = dist[a, :, 2, v, 0]
    site = victim.argmin(1)
    order = np.c_[site, 1 - site]
    center = centers(d.iloc[r])[a, site]
    return dict(
        p=p,
        dist=dist[a[:, None], order],
        nav=nav[a[:, None], order],
        site=site,
        margin=np.abs(np.diff(victim, axis=1))[:, 0],
        where=victim.min(1),
        center=center,
        plant15=(z["delay"] <= 15) & (targets == site),
        any15=z["delay"] <= 15,
    )


def load():
    d, h = development()[:2]
    g = dict(np.load(OUT / "commitpath-local.npz"))
    t = dict(np.load(OUT / "commitgrid-local.npz"))
    np.testing.assert_array_equal(g["r"], t["r"])
    z = event_rows(d, h, g)
    z.update(geometry(d, h, z))
    return d, h, z, {k: v[z["index"]] for k, v in g.items()}, {k: v[z["index"]] for k, v in t.items()}


def norm(a):
    return np.linalg.norm(a, axis=-1)


def direction(a):
    return a / norm(a)[..., None].clip(min=1)


def cosine(yaw, axis):
    yaw = np.deg2rad(yaw)
    return np.cos(yaw) * axis[..., 0] + np.sin(yaw) * axis[..., 1]


def responses(h, z, g, t):
    r = z["r"]
    slots = np.arange(10)
    n = len(r)
    a = np.arange(n)
    victim = z["v"]
    helper = g["live"] & (slots >= 5) & (slots != victim[:, None])
    p = z["p"]
    source = p[a, 2, z["k"]]
    victim_pose = p[a, 2, victim]
    x = p[:, :, 5:]
    pos = x[..., :3]
    assert (x[..., 5][np.broadcast_to(helper[:, None, 5:], x[..., 5].shape)] > 0).all()
    dual = z["dist"][:, :, :, 5:]
    track = z["nav"][:, :, :, 5:].all((1, 2))
    route = np.where(track[:, None, None], dual[..., 0], dual[..., 1])
    axis = direction(z["center"][:, None] - pos[:, 2, :, :2])
    threat = direction(source[:, None, :2] - pos[:, 2, :, :2])
    buddy = direction(victim_pose[:, None, :2] - pos[:, 2, :, :2])
    near = np.exp(-norm(source[:, None, :3] - pos[:, 2]) / 900)
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    idx = z["f"] - 8
    pre = sight[r, idx - 1, 5:, z["k"]]
    after = sight[r, idx, 5:, z["k"]] | sight[r, idx + 1, 5:, z["k"]] | sight[r, idx + 2, 5:, z["k"]]
    feet = np.load(OUT / "demosound-local.npz")["events"][r, idx - 1, z["k"], 1]
    fraction = feet[:, 1, None, None] / 32
    interpolated = pos[:, 2] * fraction + pos[:, 3] * (1 - fraction)
    step = (feet[:, 0, None] > 0) & (norm(interpolated - feet[:, None, 3:]) <= feet[:, 2, None])
    injury = x[:, 2, :, 5] > x[:, 4, :, 5]

    def reaction(i, j):
        move = pos[:, j] - pos[:, i]
        length = norm(move)
        gain = route[:, :, i] - route[:, :, j]
        ok = (abs(gain) <= np.minimum(350, 2 * length + 100)[:, None]).all(1)
        gain = np.where(ok[:, None], gain, dual[:, :, i, :, 1] - dual[:, :, j, :, 1])
        aim = x[:, i, :, 3]
        now = x[:, j, :, 3]
        approach = (gain[:, 0] >= 100) & (gain[:, 0] - gain[:, 1] >= 120) & (length >= 100)
        direct = (move[:, :, :2] * axis).sum(2)
        return np.stack(
            [
                gain[:, 0].clip(-300, 300) / 250,
                gain[:, 1].clip(-300, 300) / 250,
                direct.clip(-250, 250) / 250,
                approach,
                length.clip(0, 250) / 250,
                cosine(now, axis) - cosine(aim, axis),
                cosine(now, threat) - cosine(aim, threat),
                (move[:, :, :2] * buddy).sum(2).clip(-250, 250) / 250,
            ],
            2,
        )

    early = reaction(0, 1)
    before = reaction(1, 2)
    after_action = reaction(3, 4)
    exposure = np.stack([near, pre, after, step, injury], axis=2)
    target = z["site"] == t["site"]
    move = np.where(target[:, None], t["aim"], t["off"])[:, 5:]
    peer = np.broadcast_to(np.arange(5), (n, 5)).copy()
    for off in range(4, 0, -1):
        cand = (np.arange(5) + off) % 5
        peer = np.where(helper[:, 5:][:, cand], cand, peer)
    eligible = helper[:, 5:]
    assert (eligible[a[:, None], peer][eligible]).all()
    wrong = after_action[a[:, None], peer]
    return dict(
        available=np.load(OUT / "demosound-local.npz")["available"][r],
        early=early,
        before=before,
        response=after_action,
        wrong=wrong,
        eligible=eligible,
        exposures=exposure,
        moves=move,
        route=route[:, :, 2],
        match=target,
        lethal=z["dead"],
        near=z["where"] <= 900,
        speed=early[:, :, 4],
        priorface=cosine(x[:, 2, :, 3], axis),
        alive=g["live"][a, z["k"]],
    )


def local(d, g, z, rsp):
    r = z["r"]
    n = len(r)
    i, j = np.where(rsp["eligible"])
    helper = j + 5
    site = z["site"]
    site_id = np.arange(n)
    focus = g["route"][site_id, site]
    alt = g["route"][site_id, 1 - site]
    align = g["align"][site_id, site]
    vm = g["step"][site_id, site]
    alive = g["live"]
    carrier = g["carrier"]
    counts = alive.reshape(n, 2, 5).sum(2)
    reach = np.exp(-focus / 1000) * alive
    support = reach.reshape(n, 2, 5).sum(2)
    progress = g["step"][site_id, site, -1]
    clock = g["clock"] / 100
    side = np.c_[
        clock,
        clock**3,
        counts,
        z["dead"],
        z["age"] / 128,
        z["where"] / 1200,
        support,
        rsp["match"],
        (carrier * reach).sum(1),
        rsp["alive"],
    ]
    state = np.c_[
        side[i],
        focus[i, helper] / 2000,
        alt[i, helper] / 2000,
        reach[i, helper],
        g["health"][i, helper],
        g["gear"][i, helper],
    ]
    current = np.c_[
        state,
        align[i, helper, 0],
        align[i, helper, 3],
        vm[i, :, helper],
        g["stride"][i, -2:, helper],
        g["signals"][i, 1, helper],
        (progress[:, :5] * reach[:, :5]).sum(1)[i],
    ]
    cues = np.c_[current, rsp["exposures"][i, j]]
    models = dict(state=state, current=current, cues=cues)
    for name in ("response", "before", "wrong"):
        models[name] = np.c_[cues, rsp[name][i, j]]
    models["change"] = np.c_[cues, rsp["response"][i, j] - rsp["before"][i, j]]
    models["pretrend"] = np.c_[cues, rsp["before"][i, j] - rsp["early"][i, j]]
    return i, j, models


def aggregate(z, g, rsp):
    n = len(z["r"])
    q = np.arange(n)
    site = z["site"]
    travel = np.load(OUT / "leanclock-local.npz")["travel"][z["r"]]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[z["r"], -1]
    clock = g["clock"] / 100
    live = g["live"]
    c = g["carrier"]
    route = g["route"][q, site]
    alt = g["route"][q, 1 - site]
    weight = live * np.exp(-route / 1000)
    opp = live * np.exp(-alt / 1000)
    ct = rsp["eligible"]

    def both(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    X = np.c_[
        clock,
        clock**3,
        both(live),
        both(g["health"]),
        both(g["gear"]),
        both(weight),
        both(opp),
        weight[:, :5].max(1),
        weight[:, 5:].max(1),
        both(weight * g["health"]),
        z["where"] / 1200,
        z["age"] / 128,
        z["dead"],
        rsp["match"],
        rsp["alive"],
    ]
    carry = travel[q, site]
    bomb = np.c_[
        X,
        c.any(1),
        carry / 2500,
        travel[q, 1 - site] / 2500,
        np.exp(-carry / 700),
        (zone * c).sum(1),
        ((g["stride"][:, -2:].sum(1) < 0.5) * c).sum(1),
    ]
    v = g["step"][q, site, -1]
    head = g["align"][q, site, :, 0]
    current = np.c_[
        bomb, both(weight * v), both(weight * head), both(v), both(v > 0.45), (v * c).sum(1), (head * c).sum(1)
    ]

    def pool(x):
        distance = weight[:, 5:]
        return np.c_[
            (x[:, :, 0] * ct).sum(1),
            (x[:, :, 3] * ct).sum(1),
            (x[:, :, 5] * ct).sum(1),
            (x[:, :, 0] * distance * ct).sum(1),
            (x[:, :, 3] * distance * ct).sum(1),
        ]

    forms = dict(state=X, carrier=bomb, current=current)
    for name in ("response", "before", "wrong"):
        forms[name] = np.c_[current, pool(rsp[name])]
    forms["change"] = np.c_[current, pool(rsp["response"] - rsp["before"])]
    forms["pretrend"] = np.c_[current, pool(rsp["before"] - rsp["early"])]

    held = c.any(1)
    zone_now = (zone * c).any(1)
    rsp["outside"] = held & ~zone_now
    rsp["distant"] = rsp["outside"] & (carry >= 400)
    # Fixed speculative clock, before taking plant and round outcomes.
    # CTs can reach a 500-unit perimeter at 220 units/s, C4 travels at
    # that same rate plus 3.2s for planting. Keep unknown carrier masked.
    guard = route[:, 5:]
    defend = live[:, 5:]
    marker = (carry[:, None] / 220 + 3.2).clip(max=15)
    sight = np.load(OUT / "pastview-local.npz")["possible"][z["r"], -1, 5:, :5]
    direct = (sight & c[:, None, :5]).any(2)

    def clock_race(advance, path=guard, arrival=marker):
        span = (path - 500 - advance * 220).clip(min=0) / 220
        w = 1 / (1 + np.exp(((span - arrival) / 1.5).clip(-25, 25)))
        mass = w * defend * held[:, None]
        return np.c_[mass.sum(1), mass.max(1), (mass * g["health"][:, 5:]).sum(1)]

    still = np.zeros_like(guard)
    stand = np.c_[
        current, clock_race(still), ((guard <= 500) & defend).sum(1), direct.any(1), np.exp(-carry / 1600) * held
    ]
    forms["race"] = stand

    shifted = c[q[:, None], rotate(live)] & live
    assert (shifted.sum(1) == c.sum(1)).all()
    blocked = (sight & shifted[:, None, :5]).any((1, 2))
    count = ((guard <= 500) & defend).sum(1)
    distance = np.exp(-carry / 1600) * held
    controls = np.c_[current, count, distance]
    forms["static"] = np.c_[controls, direct.any(1)]
    forms["clock"] = np.c_[current, clock_race(still)]
    forms["fixed"] = np.c_[forms["static"], clock_race(still, arrival=7)]
    forms["alternate"] = np.c_[forms["static"], clock_race(still, path=alt[:, 5:])]
    forms["no_sight"] = np.c_[controls, clock_race(still)]
    forms["other_sight"] = np.c_[forms["no_sight"], blocked]
    forms["any_sight"] = np.c_[forms["no_sight"], sight.any((1, 2))]

    for key, name in (("rush", "response"), ("swap", "wrong"), ("stale", "before")):
        rate = rsp[name][:, :, 0] * ct
        forms[key] = np.c_[stand, clock_race(rate) - clock_race(still)]
    return forms


def fits(d, z, group, forms, y, possible):
    assert not y[~possible].any()
    out = {k: np.zeros(len(y)) for k in forms}
    used = np.zeros(len(z["r"]), int)
    for train, test in partners(d, z["r"], 0, "both", True):
        used += test
        a = train[group] & possible
        b = test[group] & possible
        if not b.any():
            continue
        for name, x in forms.items():
            mu = x[a].mean(0)
            sd = x[a].std(0).clip(min=0.1)
            reg = fitlog(((x[a] - mu) / sd).clip(-5, 5), y[a], 0.012)
            out[name][b] = reg.predict_proba(((x[b] - mu) / sd).clip(-5, 5))[:, 1]
    np.testing.assert_array_equal(used, np.ones(len(used)))
    return out


def paired(d, z, rsp, i, j, rows):
    near = rsp["near"][i]
    dead = z["dead"][i]
    remote = rsp["route"][i, 0, j] > 900
    view = rsp["exposures"][i, j, 1:3].any(1)
    injured = rsp["exposures"][i, j, 4] > 0
    step = rsp["exposures"][i, j, 3] > 0
    for scope, keep in dict(
        death=dead,
        near=dead & near,
        nonfatal=~dead & near,
        far=dead & ~near,
        remote=dead & near & remote,
        onsite=dead & near & ~remote,
        remote_control=~dead & near & remote,
        unseen=dead & near & ~view & ~injured,
        step=dead & near & step & rsp["available"][i],
        exposed=dead & near & (view | injured),
        matched=dead & near & rsp["match"][i],
        other=dead & near & ~rsp["match"][i],
    ).items():
        if keep.sum() < 60:
            continue
        ix = i[keep]
        slot = j[keep]
        stats = bootstrap(d, z["r"][ix])
        for task, k, scale in [
            ("closing", 0, 250),
            ("direct", 2, 250),
            ("advance", 3, 1),
            ("turn", 5, 1),
            ("toward_shooter", 6, 1),
        ]:
            earlier, pre, post = [rsp[m][ix, slot, k] * scale for m in ("early", "before", "response")]
            for name, delta in [
                ("shift", post - pre),
                ("pretrend", pre - earlier),
                ("acceleration", post - 2 * pre + earlier),
            ]:
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        model=name,
                        n=len(ix),
                        events=len(np.unique(ix)),
                        early=earlier.mean(),
                        prior=pre.mean(),
                        after=post.mean(),
                        **stats(delta),
                    )
                )


def contrasts(d, z, rsp, i, j, rows):
    # Pre-event overlap weights for a descriptive fatal-minus-nonfatal
    # comparison. No eventual plant or forecast endpoint enters the match.
    n = len(z["r"])
    q = np.arange(n)
    p = z["p"][:, 2]
    live = p[:, :, 5] > 0
    pressure = np.exp(-z["dist"][:, 0, 2, :, 0] / 1000) * live
    prior = p[q, z["v"]]
    src = p[q, z["k"]]
    clock = d.seconds.to_numpy()[z["r"]] / 100
    known = np.c_[
        clock,
        z["age"] / 128,
        z["where"] / 1000,
        z["margin"] / 1000,
        prior[:, 5:7] / 100,
        prior[:, 7] / 5000,
        src[:, 5] / 100,
        src[:, 7] / 5000,
        norm(prior[:, :3] - src[:, :3]) / 900,
        live.reshape(n, 2, 5).sum(2),
        pressure.reshape(n, 2, 5).sum(2),
    ]
    field = np.c_[
        known[i],
        rsp["route"][i, :, j] / 1000,
        rsp["exposures"][i, j, :2],
        rsp["priorface"][i, j],
        rsp["early"][i, j],
        rsp["before"][i, j],
    ]
    y = z["dead"][i]
    prob = fits(d, z, i, dict(match=field), y, y | ~y)["match"]
    weights = np.where(y, 1 - prob, prob)
    near = rsp["near"][i]
    remote = rsp["route"][i, 0, j] > 900
    for scope, keep in dict(near=near, remote=near & remote, local=near & ~remote).items():
        series = pd.factorize(d.series.iloc[z["r"][i[keep]]])[0]
        M = series.max() + 1
        boot = np.random.default_rng(16).multinomial(M, np.ones(M) / M, size=5000)

        def share(value, w, mask=keep, cluster=series, draws=boot):
            a = w[mask]
            b = a * value[mask]
            return b.sum() / a.sum(), (draws @ np.bincount(cluster, b)) / (draws @ np.bincount(cluster, a)).clip(1)

        for task, k, scale in [("direct", 2, 250), ("advance", 3, 1)]:
            delta = (rsp["response"][i, j, k] - rsp["before"][i, j, k]) * scale
            for name, w in [("raw_gap", np.ones(len(i))), ("weighted_gap", weights)]:
                a, b = share(delta, w * y)
                x, t = share(delta, w * (~y))
                lo, hi = np.quantile(b - t, [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=name,
                        n=keep.sum(),
                        positive=y[keep].sum(),
                        events=len(np.unique(i[keep])),
                        score=a,
                        base=x,
                        gain=a - x,
                        low=lo,
                        high=hi,
                    )
                )
    # Within the same event, compare remote responders to allies already
    # on that side. One vote per event with at least one of each.
    remote = rsp["route"][:, 0] > 900
    far = rsp["eligible"] & remote
    local = rsp["eligible"] & ~remote
    sample = z["dead"] & rsp["near"] & far.any(1) & local.any(1)
    for task, k, scale in [("direct", 2, 250), ("advance", 3, 1)]:
        change = (rsp["response"][:, :, k] - rsp["before"][:, :, k]) * scale
        a, b = [((change * m).sum(1) / m.sum(1).clip(1))[sample] for m in (far, local)]
        rows.append(
            dict(
                scope="same_hit",
                task=task,
                model="remote_local",
                n=len(a),
                score=a.mean(),
                base=b.mean(),
                **bootstrap(d, z["r"][sample])(a - b),
            )
        )


def evaluate(d, z, rsp, task, forms, group, y, possible, rows):
    p = fits(d, z, group, forms, y, possible)
    r = z["r"][group]
    near = rsp["near"][group]
    dead = z["dead"][group]
    n = len(load_forecasts()[0])
    multi = rsp["eligible"].sum(1)[group] > 1
    focal = dead & near
    basic = "cues" if task == "move5" else "current"
    tests = [
        ("current", "state"),
        ("response", basic),
        ("response", "before"),
        ("response", "wrong"),
        ("change", basic),
        ("change", "pretrend"),
    ]
    tests += [("cues", "current")] if basic == "cues" else [("carrier", "state"), ("current", "carrier")]
    if basic == "current":
        tests += [("race", "current"), ("rush", "race"), ("rush", "stale"), ("rush", "swap")]
    for name, use in dict(
        death=dead,
        near=focal,
        far=dead & ~near,
        core=focal & (r < n),
        extra=focal & (r >= n),
        multiple=focal & multi,
        nonfatal=~dead & near,
        outside=focal & rsp["outside"][group],
        distant=focal & rsp["distant"][group],
        all=group >= 0,
    ).items():
        if use.sum() < 40:
            continue
        stats = bootstrap(d, r[use])
        a = y[use]
        extra = []
        if name in ("death", "near", "outside", "distant") and basic == "current":
            extra = [
                ("clock", "current"),
                ("static", "current"),
                ("race", "static"),
                ("race", "fixed"),
                ("race", "alternate"),
                ("race", "no_sight"),
                ("race", "other_sight"),
                ("race", "any_sight"),
            ]
        for key, old in tests + extra:
            v = p[key][use]
            base = p[old][use]
            loss = (a - v) ** 2
            ref = (a - base) ** 2
            rows.append(
                dict(
                    task=task,
                    scope=name,
                    model=key,
                    ref=old,
                    n=len(a),
                    events=len(np.unique(group[use])),
                    positive=a.sum(),
                    pred=v.mean(),
                    score=loss.mean(),
                    base=ref.mean(),
                    **stats(ref - loss),
                )
            )
    if task not in ("move5", "plant15"):
        return p
    groups = dict(near=focal, outside=focal & rsp["outside"][group], distant=focal & rsp["distant"][group])
    if task == "plant15":
        distant = groups["distant"]
        groups.update(distant_core=distant & (r < n), distant_extra=distant & (r >= n))
    for scope, eligible in groups.items():
        for model in [basic, "response"] if basic == "cues" else [basic, "response", "race"]:
            values = p[model]
            for threshold in [0.4, 0.6]:
                pick = np.flatnonzero(eligible & (values >= threshold))
                if not len(pick):
                    continue
                # One name at each clock. Then the first selected clock in a round.
                order = pick[np.lexsort((-values[pick], d.seconds.to_numpy()[r[pick]], z["key"][group[pick]]))]
                chosen = order[np.unique(z["key"][group[order]], return_index=True)[1]]
                valid = y[chosen]
                v = values[chosen]
                if len(valid) < 12:
                    continue
                row = dict(
                    task=task + "_call",
                    scope=scope,
                    model=model,
                    cut=threshold,
                    n=len(chosen),
                    positive=valid.sum(),
                    score=valid.mean(),
                    base=v.mean(),
                    **bootstrap(d, r[chosen])(valid - v),
                )
                if task == "plant15":
                    row["other_site"] = (z["any15"][group[chosen]] & ~valid).sum()
                    row["no_plant15"] = (~z["any15"][group[chosen]]).sum()
                    arena = pd.factorize(d["map"].iloc[r[chosen]])[0]
                    numbers = np.bincount(arena)
                    hits = np.bincount(arena, valid.astype(float))
                    if len(numbers) > 1:
                        omit = (valid.sum() - hits) / (len(valid) - numbers)
                        row["omit_min"] = omit.min()
                        row["omit_max"] = omit.max()
                    row["lead5"] = (valid & (z["delay"][group[chosen]] >= 5)).sum()
                    row["opportunities"] = len(np.unique(z["key"][group[eligible]]))
                    row["eligible_positive"] = len(np.unique(z["key"][group[eligible & y]]))
                    row["median_lead"] = np.median(z["delay"][group[chosen[valid]]]) if valid.any() else np.nan
                    row["t_win"] = d.win.to_numpy()[r[chosen]].mean()
                rows.append(row)
    return p


def main():
    d, h, z, g, t = load()
    rsp = responses(h, z, g, t)
    i, j, individual = local(d, g, z, rsp)
    q = np.arange(len(z["r"]))
    rows = []
    print("preplant clocks missing a nonterminal five-second endpoint", int(t["missing"].sum()), "of", len(t["r"]))
    paired(d, z, rsp, i, j, rows)
    contrasts(d, z, rsp, i, j, rows)
    eventforms = aggregate(z, g, rsp)
    room = g["route"][i, z["site"][i], j + 5] >= 300
    evaluate(d, z, rsp, "move5", individual, i, rsp["moves"][i, j], room, rows)
    for task, y in dict(plant15=z["plant15"], ct_win=d.win.to_numpy()[z["r"]] == 0).items():
        evaluate(d, z, rsp, task, eventforms, q, y, q >= 0, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachturn.csv", index=False, float_format="%.9g")
    print(
        df.query("scope=='near' and ref==ref")[
            ["task", "model", "ref", "n", "positive", "score", "base", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Development replay study of converting a recent T kill into a plant.

At regular preplant pauses require C4 held by a living T and at least
one living T who killed a CT by firearm in the last 320 ticks inclusive
of now, exclusive of the prior pause. Kills before the first opportunity,
early round endings, dead killers, a loose bomb and already-planted rounds
are not all represented. Trade means the CT had killed a T by firearm
1 to 128 ticks before that kill. Select the newest surviving trade first,
even if the trader went on to kill again, else the newest qualifying kill.
Break ties by slot. Assume shared friendly telemetry, public kill feed
and counts. No private opponent coordinates, gear or current HP.
Anonymous step estimates from bayview16 use in-range messages without
a friendly counterpart in a 125ms bin in the last half second. Quiet
requires no own firearm discharge, HP loss or sampled potential sight
of an opponent in a second. No evidence of actual hearing or intent.

Any plant within 15s is a hit. Soon uses 8s. Convert and loss split
hits by eventual T win. Success includes wins by 15s without a plant.
Danger means the carrier takes opposing firearm damage first, follow
and exposed are outgoing or incoming first for the selected killer.
Ties are neither. Death is carrier death by any means. These personal
outcomes use 192 ticks or round end. All models are ridge regressions
on binary outcomes clipped to [0,1]. Fit on all qualifying clocks,
excluding test teams, event and map together. Brier, risk and stability
gains are paired loss reductions with pointwise 95% series resampling
intervals on fixed held predictions. Stability also removes one map
at a time without refitting. Multiple comparisons, development only.

Base uses clock, kill feed, friendly loadouts, live counts. Site adds
current zone occupancy, route and straight distance to radar footprints
per radargrid16 (linear fallback for invalid nav snaps). Focus is the
carrier's nearer site by directed route. Access adds sum and maximum
of exp(-other living T route / 700) and their count within 600 units.
Flag only adds presence within 600. Target adds one interaction of site
access and proximity to carrier. Alternative versions use other site,
straight line or ally positions one second earlier with current focus.
Distance pools only ally proximity to carrier. Simple combines target
and distance. Squad uses several summaries including other-site pressure.
Cue adds anonymous step and quiet counts and role indicators. Total
adds aggregate progress and motion in the last second. March omits cues.
Own adds carrier motion, with another T, prior second and opposite site
controls. Helper adds escort coordination. Killer adds the selected
killer's position, state and motion, wrong cycles among live noncarriers
only if killer isn't the carrier. Motion can predate the kill. Risk
separately tests carrier cue interactions vs lag, ally, and killer,
controlling team totals. Peer controls fall back to self when alone.

Outside means the carrier is outside both plant zones. Unless stated,
arrival, stability, paired and policy rows use outside pauses. Middle
is 400 to <1800 route units. First requires the round's earliest eligible
pause also be outside. Run/go and away are >100 units of progress or
retreat over the last second. Wait includes both retreat and staying.
Lead requires the selected killer >150 units ahead of carrier by route.
Bridge means at least one other T within 600 route units of focus.
Pack requires two. Rate gain is plant frequency minus total forecast.
Review gain is mean carrier death. Paired contrasts use different rounds
of same demo and focus with a live ally. Match within 30 seconds, 350
route units and one survivor per side, greedily without replacement.
Balance HP, gear and kill age. Match carrier run status for bridge and
bridge status for other comparisons. These associations cannot establish
benefit of moving, waiting, or causing an ally to enter a site.

Call and arrival select first qualifying clock per round for each rule,
independently. Lead is median seconds among hits. Call gain is precision.
Arrival gain compares observed plant rate with site probability on those
calls. Breakdown gain uses correct calls per eligible round, including
zero for abstentions. Later counts plants after 15s. Paired_call gives
differences per eligible round and same-round changes in call timing.
Examples printed locally are selected illustrations, not typical plays.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from rotateroute16 import bootstrap


def clock(d):
    t = 64 * d.seconds.to_numpy(int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        start = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"][:, 0]
        t[ix] += start[d["round"].to_numpy()[ix] - 1]
    return t


def record(d, h):
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[log[:, 5] == 1, :5]
    assert np.all(np.diff(log[:, 0]) >= 0)
    t = clock(d)
    age = np.full((len(d), 5), 999)
    trade = np.zeros_like(age, bool)
    opener = np.zeros_like(age, bool)
    for _, ix in d.groupby(["series", "demo", "round"]).indices.items():
        assert np.all(np.diff(t[ix]) >= 320)
        a, b = np.searchsorted(log[:, 0], [ix.min(), ix.min() + 1])
        _, when, who, victim, gun = log[a:b].T
        assert np.all(np.diff(when) >= 0)
        for j in np.flatnonzero((who >= 0) & (who < 5) & (victim >= 5) & (gun == 1)):
            lag = t[ix] - when[j]
            current = ix[(lag >= 0) & (lag < 320)]
            assert len(current) <= 1
            actor = who[j]
            prior = (
                (when < when[j])
                & (when >= when[j] - 128)
                & (who == victim[j])
                & (gun == 1)
                & (victim >= 0)
                & (victim < 5)
            )
            if not prior.any():
                current = current[~trade[current, actor]]
            age[current, actor] = t[current] - when[j]
            trade[current, actor] = prior.any()
            opener[current, actor] = (when == when[0]).sum() == 1 and j == 0
    live = h[:, -1, :5, 5] > 0
    pre = ~h[:, -1, :, 13].any(1)
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0] > 0
    return dict(age=age, trade=trade, opener=opener, live=live, pre=pre, carrier=carrier)


def design(d, h):
    z = record(d, h)
    elig = (z["live"] & (z["age"] < 320)).any(1) & z["pre"] & z["carrier"].any(1)
    r = np.flatnonzero(elig)
    n = len(r)
    row = np.arange(n)
    t = {key: v[r] for key, v in z.items()}
    t["r"] = r
    active = t["live"]
    cap = t["carrier"]
    aid = active & ~cap
    carrier = cap.argmax(1)
    assert (cap.sum(1) == 1).all() and not (cap & ~active).any()
    # Prefer a recent trade if several different living Ts just killed.
    credit = np.where(active & (t["age"] < 320), t["age"] - 320 * t["trade"], 999)
    hero = credit.argmin(1)
    assert (credit[row, hero] < 320).all()
    age = t["age"][row, hero]
    trade = t["trade"][row, hero]
    hero_is_cap = hero == carrier

    def cycle(k, mask):
        a = (k[:, None] + np.arange(1, 6)) % 5
        return a[row, mask[row[:, None], a].argmax(1)]

    other = cycle(carrier, active)
    wrong = np.where(hero_is_cap, hero, cycle(hero, aid))
    counts = active.sum(1)
    ct = (h[r, -1, 5:, 5] > 0).sum(1)
    assert (ct >= 1).all()
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][r, :, :, :5]
        np.testing.assert_array_equal(f["lags"], [128, 96, 64, 32, 0])
    near = dist[row, :, -1, carrier, 0].argmin(1)
    route = dist[row, near, :, :, 0]
    line = dist[row, near, :, :, 1]
    far = dist[row, 1 - near, :, :, 0]
    current = route[:, -1]
    alternate = far[:, -1]
    history = h[r, -5:, :5]
    player = history[:, -1]
    gap = np.linalg.norm(history[:, :, :, :3] - history[row, :, carrier, :3][:, :, None], axis=3)
    spacing = gap[:, -1]
    route_now = current[row, carrier]
    reach = np.exp(-current / 700) * active
    support = np.exp(-spacing / 550) * aid
    ahead = (current + 150 < route_now[:, None]) & aid
    behind = (current > route_now[:, None] + 150) & aid
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, :5] > 0
    inside = zone[row, carrier]
    hands = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, :5]
    armed = (hands[:, :, 0] >= 4) & (hands[:, :, 1] > 0) & (hands[:, :, 2] == 0)
    ageclock = d.seconds.to_numpy()[r] / 100
    hp = player[:, :, 5] / 100
    gear = player[:, :, 7] / 5000
    a = np.load(OUT / "bayview-local.npz")
    lookup = np.full((len(d), 5), -1)
    use = a["i"] < 5
    lookup[a["r"][use], a["i"][use]] = np.flatnonzero(use)
    ix = lookup[r]
    np.testing.assert_array_equal(ix >= 0, active)
    step = a["now"][ix] & active
    quiet = a["quiet"][ix] & active
    base = np.c_[
        np.ones(n),
        ageclock,
        ageclock**2,
        ageclock >= 0.9,
        age / 320,
        counts,
        ct,
        counts == 1,
        ct == 1,
        (counts > ct),
        counts * ct / 10,
        hp.sum(1),
        gear.sum(1),
        hp[row, carrier],
        gear[row, carrier],
        trade,
        hero_is_cap,
        t["opener"][row, hero],
        (credit < 320).sum(1),
        armed[row, carrier],
        armed.sum(1),
    ]
    site = np.c_[
        inside,
        route_now / 1500,
        route_now < 400,
        reach[row, carrier],
        line[row, -1, carrier] / 1500,
        alternate[row, carrier] / 1500,
        np.exp(-alternate[row, carrier] / 700),
        zone.sum(1),
    ]
    support_state = np.c_[
        support.sum(1),
        support.max(1),
        reach.sum(1),
        (reach * aid).max(1),
        ahead.sum(1),
        behind.sum(1),
        (support * reach).sum(1),
        ((current < 600) & aid).sum(1),
        (np.exp(-alternate / 700) * aid).sum(1),
    ]
    action = np.c_[
        step.sum(1), step[row, carrier], quiet.sum(1), quiet[row, carrier], step[row, hero], quiet[row, hero]
    ]

    def motion(path, end):
        delta = (path[:, end - 2] - path[:, end]).clip(-250, 250) / 200
        change = history[:, end, :, :2] - history[:, end - 2, :, :2]
        speed = np.linalg.norm(change, axis=2).clip(0, 260) / 200
        gain = (path[:, end - 1] - path[:, end]).clip(-125, 125) / 100
        return np.stack((delta, gain, speed, delta > 0.5, delta < -0.5), axis=2) * active[:, :, None]

    move = motion(route, -1)
    old = motion(route, -3)
    opp = motion(far, -1)
    pooled = np.c_[move.sum(1), move[:, :, 0].max(1), move[:, :, 0].min(1)]

    def role(delta, k):
        m = delta[row, k]
        return np.c_[m, m[:, 0] * reach[row, carrier], m[:, 0] * support.max(1)]

    def specialist(k):
        return np.c_[
            reach[row, k],
            support[row, k],
            hp[row, k],
            ahead[row, k],
            armed[row, k],
            move[row, k, :3],
            move[row, k, 0] * move[row, carrier, 0],
            move[row, k, 0] * ahead[row, k],
        ]

    def helpblock(dd):
        p = dd[:, :, 0]
        return np.c_[
            (support * p).sum(1),
            (ahead * p).sum(1),
            (behind * p).sum(1),
            (reach * aid * p).sum(1),
            ((p > 0.5) & aid).sum(1) * move[row, carrier, 3],
            ((p < -0.5) & aid).sum(1) * move[row, carrier, 3],
        ]

    blocks = dict(
        base=base,
        site=site,
        squad=support_state,
        cue=action,
        total=pooled,
        own=role(move, carrier),
        peer=role(move, other),
        old=role(old, carrier),
        far=role(opp, carrier),
        helper=helpblock(move),
        stale=helpblock(old),
        killer=specialist(hero),
        wrong=specialist(wrong),
    )
    baseline = ["base", "site", "squad"]
    plans = dict(base=["base"], site=["base", "site"], squad=baseline, cue=baseline + ["cue"])

    def focus(path):
        e = np.exp(-path / 700) * aid
        return np.c_[e.sum(1), e.max(1), ((path <= 600) & aid).sum(1), (e * support).sum(1)]

    blocks.update(
        distance=np.c_[support.sum(1), support.max(1)],
        front=np.c_[ahead.sum(1), behind.sum(1)],
        target=focus(current),
        alternate=focus(alternate),
        straight=focus(line[:, -1]),
        before=focus(route[:, -3]),
        othermove=np.c_[old.sum(1), old[:, :, 0].max(1), old[:, :, 0].min(1)],
        opposite=np.c_[opp.sum(1), opp[:, :, 0].max(1), opp[:, :, 0].min(1)],
    )
    for name in ["distance", "front", "target", "alternate", "straight", "before"]:
        plans[name] = ["base", "site", name]
    blocks["access"] = blocks["target"][:, :3]
    blocks["flag"] = (((current <= 600) & aid).any(1))[:, None]
    plans["access"] = plans["site"] + ["access"]
    plans["flag"] = plans["site"] + ["flag"]
    plans["simple"] = plans["distance"] + ["target"]
    plans["distant"] = plans["distance"] + ["alternate"]
    plans["othermove"] = baseline + ["cue", "othermove"]
    plans["opposite"] = baseline + ["cue", "opposite"]
    plans["march"] = baseline + ["total"]
    core = baseline + ["cue", "total"]
    plans["total"] = core
    for name in ("own", "peer", "old", "far"):
        plans[name] = core + [name]
    plans.update(
        helper=core + ["own", "helper"],
        stale=core + ["own", "stale"],
        killer=core + ["own", "helper", "killer"],
        wrong=core + ["own", "helper", "wrong"],
    )
    col = {}
    stop = 0
    for name, v in blocks.items():
        col[name] = np.arange(stop, stop + v.shape[1])
        stop += v.shape[1]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    first = np.zeros(n, bool)
    first[np.unique(seq, return_index=True)[1]] = True
    dm = move[row, carrier, 0]
    prog = line[row, -3, carrier] - line[row, -1, carrier]
    t.update(
        armed=armed,
        quiet=quiet,
        step=step,
        past_step=a["past"][ix] & active,
        other=other,
        bridge=((current <= 600) & aid).any(1),
        other_site=((alternate <= 600) & aid).any(1),
        route_far=alternate[row, carrier],
        same=((current <= 600) & aid).sum(1),
        own_gear=gear[row, carrier],
        c=carrier,
        j=hero,
        swap=wrong,
        active_trade=trade,
        selfkill=hero_is_cap,
        since=age,
        first=first,
        seq=seq,
        dist=route_now,
        zone=inside,
        run=dm > 0.5,
        away=dm < -0.5,
        still=abs(dm) <= 0.5,
        advance=dm * 200,
        past=old[row, carrier, 0] > 0.5,
        opposite=opp[row, carrier, 0] > 0.5,
        agreed=(dm > 0.5) & (prog > 50),
        leader=ahead[row, hero],
        joint=(aid & (move[:, :, 0] > 0.5)).any(1),
        heading=move[row, hero, 0] > 0.5,
        close=(support.max(1) >= np.exp(-600 / 550)),
        now=step[row, carrier],
        ahead=ahead.any(1),
        health=hp[row, carrier],
        count=counts,
        foe=ct,
        already=inside,
        site=near,
        time=ageclock,
        straight=prog,
        motion=move[row, carrier, 2] * 200,
    )
    return (
        t,
        np.column_stack(list(blocks.values())),
        {name: np.concatenate([col[j] for j in parts]) for name, parts in plans.items()},
    )


def targets(d, t):
    from defuseaudit16 import round_limits

    r = t["r"]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    stop = round_limits(d)[r] / 64
    assert (delay > 0).all() and ((delay <= stop) | ~np.isfinite(delay)).all()
    win = d.win.to_numpy(bool)[r]
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]

    def order(slot):
        a = np.arange(len(r))
        out = g[a, slot]
        inc = g[a, :, slot]
        out = np.where(out == 0, 999, out).min(1)
        inc = np.where(inc == 0, 999, inc).min(1)
        return (out < inc) & (out <= 192), (inc < out) & (inc <= 192)

    _, danger = order(t["c"])
    follow, exposed = order(t["j"])
    death = np.load(OUT / "outcomes-local.npz")["when"][r, t["c"]]
    assert (death >= 0).all()
    t.update(delay=delay, stop=stop)
    plant = delay <= 15
    return dict(
        plant=plant,
        soon=delay <= 8,
        win=win,
        success=(plant | ((stop <= 15) & win)),
        convert=plant & win,
        loss=plant & ~win,
        danger=danger,
        death=(death > 0) & (death <= 192),
        follow=follow,
        exposed=exposed,
    )


def compare(d, t, x, mods, y, rows):
    r = t["r"]
    p = fit(d, r, x, np.column_stack(list(y.values())), mods)
    beyond = ~t["zone"]
    swap = t["swap"] != t["j"]
    post = t["since"] >= 64
    for scope, mask in dict(
        all=r >= 0,
        outside=beyond,
        trade=t["active_trade"],
        trade_outside=t["active_trade"] & beyond,
        first=t["first"] & beyond,
        earlier=post & beyond,
        escort=swap & beyond,
        mid=beyond & (t["dist"] >= 400) & (t["dist"] < 1800),
    ).items():
        ci = bootstrap(d, r[mask])
        for j, (target, label) in enumerate(y.items()):
            if target not in ("plant", "win") and scope not in ("outside", "trade", "all"):
                continue
            err = {name: (f[mask, j] - label[mask]) ** 2 for name, f in p.items()}
            for name, ref in [
                ("site", "base"),
                ("target", "site"),
                ("front", "site"),
                ("distance", "site"),
                ("target", "alternate"),
                ("target", "straight"),
                ("target", "before"),
                ("simple", "distance"),
                ("simple", "target"),
                ("simple", "distant"),
                ("squad", "simple"),
                ("march", "squad"),
                ("total", "othermove"),
                ("total", "opposite"),
                ("squad", "site"),
                ("cue", "squad"),
                ("total", "cue"),
                ("own", "total"),
                ("own", "peer"),
                ("own", "old"),
                ("own", "far"),
                ("helper", "own"),
                ("helper", "stale"),
                ("killer", "helper"),
                ("killer", "wrong"),
            ]:
                if name in [
                    "target",
                    "distance",
                    "front",
                    "simple",
                    "othermove",
                    "opposite",
                    "march",
                ] and target not in ["win", "plant", "convert"]:
                    continue
                rows.append(
                    dict(
                        score="brier",
                        scope=scope,
                        task=target,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        rate=label[mask].mean(),
                        estimate=p[name][mask, j].mean(),
                        loss=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )
    return p


def rates(d, t, y, p, rows):
    r = t["r"]
    advanced = t["run"]
    for group, scope in dict(
        outside=~t["zone"],
        trade=~t["zone"] & t["active_trade"],
        escort=~t["zone"] & ~t["selfkill"],
        first=~t["zone"] & t["first"],
    ).items():
        for name, mask in dict(
            all=r >= 0,
            run=advanced,
            away=t["away"],
            still=t["still"],
            confirmed=t["agreed"],
            push_both=advanced & t["joint"],
            push_lone=advanced & ~t["joint"],
            wait_both=~advanced & t["joint"],
            wait_lone=~advanced & ~t["joint"],
            lead=t["leader"],
            lead_go=t["leader"] & advanced,
            lead_wait=t["leader"] & ~advanced,
            hero_go=t["heading"],
            hero_wait=~t["heading"],
            cue=t["now"],
            cue_go=t["now"] & advanced,
            cue_wait=t["now"] & ~advanced,
            near=t["close"],
            far=~t["close"],
        ).items():
            q = scope & mask
            if q.sum() < 12:
                continue
            rows.append(
                dict(
                    score="rate",
                    scope=group,
                    model=name,
                    n=q.sum(),
                    estimate=p["own"][q, 0].mean(),
                    baseline=p["total"][q, 0].mean(),
                    rate=y["plant"][q].mean(),
                    distance=t["dist"][q].mean(),
                    **{k: v[q].mean() for k, v in y.items()},
                    **bootstrap(d, r[q])(y["plant"][q] - p["total"][q, 0]),
                )
            )
    for group, scope in dict(
        outside=~t["zone"], trade=~t["zone"] & t["active_trade"], distant=~t["zone"] & (t["dist"] >= 400)
    ).items():
        for key, mask in dict(
            go=advanced,
            follow=t["leader"] & advanced,
            both=advanced & t["joint"],
            move50=p["own"][:, 0] >= 0.5,
            move60=p["own"][:, 0] >= 0.6,
            state50=p["squad"][:, 0] >= 0.5,
            state60=p["squad"][:, 0] >= 0.6,
            team50=p["total"][:, 0] >= 0.5,
            team60=p["total"][:, 0] >= 0.6,
        ).items():
            q = np.flatnonzero(scope & mask)
            a = q[np.unique(t["seq"][q], return_index=True)[1]]
            if len(a) < 10:
                continue
            target = y["plant"][a]
            model = "squad" if key.startswith("state") else ("total" if key.startswith("team") else "own")
            rows.append(
                dict(
                    score="call",
                    scope=group,
                    model=key,
                    n=len(a),
                    rate=target.mean(),
                    estimate=p[model][a, 0].mean(),
                    lead=np.median(t["delay"][a[target]]) if target.any() else np.nan,
                    miss=(~target).sum(),
                    hit=target.sum(),
                    win=y["win"][a].mean(),
                    danger=y["danger"][a].mean(),
                    death=y["death"][a].mean(),
                    **bootstrap(d, r[a])(target.astype(float)),
                )
            )
    for status, mask in dict(
        success=y["plant"] & y["win"], miss=~y["plant"] & ~y["win"], no_prompt_plant=~y["plant"] & y["win"]
    ).items():
        q = np.flatnonzero(t["active_trade"] & ~t["zone"] & t["run"] & mask & ~t["selfkill"] & (t["since"] >= 64))
        if len(q):
            a = q[np.argmax((p["own"] - p["total"])[q, 0])]
            print(
                status,
                r[a],
                d["map"].iloc[r[a]],
                d["round"].iloc[r[a]],
                d.seconds.iloc[r[a]],
                t["c"][a],
                t["j"][a],
                t["since"][a],
                t["dist"][a],
                t["advance"][a],
                t["delay"][a],
                t["stop"][a],
                p["total"][a, 0],
                p["own"][a, 0],
            )


def personal(d, t, y, rows):
    r = t["r"]
    c = t["c"]
    j = t["j"]
    idx = np.arange(len(r))
    avail = t["count"] >= 2
    quiet = t["quiet"]
    step = t["step"]
    past = t["past_step"]
    solo = np.c_[
        np.ones(len(r)),
        t["time"],
        t["since"] / 320,
        t["count"],
        t["foe"],
        t["health"],
        t["selfkill"],
        t["active_trade"],
        np.exp(-t["dist"] / 650),
        t["zone"],
        t["motion"] / 250,
        t["run"],
        t["away"],
        t["close"],
        t["ahead"],
        t["armed"][idx, c],
    ]
    team = np.c_[step.sum(1), past.sum(1), quiet.sum(1), quiet[idx, c]]
    support = t["ahead"]

    def marked(s, k):
        return np.c_[s[idx, k], s[idx, k] & quiet[idx, c], s[idx, k] & support, s[idx, k] & t["run"]]

    blocks = dict(
        solo=solo,
        team=team,
        now=marked(step, c),
        peer=marked(step, t["other"]),
        old=marked(past, c),
        hero=marked(step, j),
    )
    forms = dict(solo=["solo"], team=["solo", "team"])
    for name in ("now", "peer", "old", "hero"):
        forms[name] = forms["team"] + [name]
    pos = {}
    offset = 0
    for name, x in blocks.items():
        pos[name] = np.arange(offset, offset + x.shape[1])
        offset += x.shape[1]
    f = {name: np.concatenate([pos[j] for j in vals]) for name, vals in forms.items()}
    pred = fit(d, r, np.column_stack(list(blocks.values())), np.column_stack(list(y.values())), f)
    outside = ~t["zone"]
    for scope, m in dict(
        outside=outside, ally=outside & avail, trade=outside & t["active_trade"], quiet=outside & quiet[idx, c]
    ).items():
        ci = bootstrap(d, r[m])
        for target in ["plant", "win", "death", "danger", "follow", "exposed"]:
            a = list(y).index(target)
            for left, right in [("team", "solo"), ("now", "team"), ("now", "old"), ("now", "peer"), ("now", "hero")]:
                err = (pred[left][m, a] - y[target][m]) ** 2
                ref = (pred[right][m, a] - y[target][m]) ** 2
                rows.append(
                    dict(
                        score="risk",
                        scope=scope,
                        model=left,
                        ref=right,
                        task=target,
                        n=m.sum(),
                        rate=y[target][m].mean(),
                        estimate=pred[left][m, a].mean(),
                        loss=err.mean(),
                        baseline=ref.mean(),
                        **ci(ref - err),
                    )
                )
    for scope, ok in dict(outside=outside, trade=outside & t["active_trade"], first=outside & t["first"]).items():
        for key, s in dict(
            all=r >= 0,
            now=t["now"],
            none=~t["now"],
            old=past[idx, c],
            peer=step[idx, t["other"]],
            quiet=t["now"] & quiet[idx, c],
            active=t["now"] & ~quiet[idx, c],
            alone=t["now"] & ~support,
            screen=t["now"] & support,
            ready=t["now"] & t["armed"][idx, c],
            empty=t["now"] & ~t["armed"][idx, c],
            trade=t["now"] & t["active_trade"],
            retreat=t["now"] & t["away"],
            go=t["now"] & t["run"],
            hold=t["now"] & t["still"],
        ).items():
            use = ok & s
            if use.sum() < 10:
                continue
            rows.append(
                dict(
                    score="review",
                    scope=scope,
                    model=key,
                    n=use.sum(),
                    rate=y["death"][use].mean(),
                    estimate=pred["now"][use, list(y).index("death")].mean(),
                    baseline=pred["team"][use, list(y).index("death")].mean(),
                    **{a: b[use].mean() for a, b in y.items()},
                    **bootstrap(d, r[use])(y["death"][use].astype(float)),
                )
            )


def arrival(d, t, y, p, rows):
    r = t["r"]
    seq = t["seq"]
    near = t["bridge"]
    outside = ~t["zone"]
    middle = (t["dist"] >= 400) & (t["dist"] < 1800)
    maps = d["map"].to_numpy()[r]
    a = t["active_trade"]
    for scope, keep in dict(
        all=outside,
        trade=outside & a,
        first=outside & t["first"],
        middle=outside & middle,
        trade_mid=outside & middle & a,
        late=outside & (t["since"] >= 64),
        distinct=outside & ~t["selfkill"],
    ).items():
        for model in ("target", "simple", "access", "flag"):
            for key in ("plant", "win"):
                col = list(y).index(key)
                err = (p[model][:, col] - y[key]) ** 2
                ref = (p["site"][:, col] - y[key]) ** 2
                diff = ref - err
                leave = [diff[keep & (maps != name)].mean() for name in np.unique(maps[keep])]
                rows.append(
                    dict(
                        score="stability",
                        scope=scope,
                        model=model,
                        ref="site",
                        task=key,
                        n=keep.sum(),
                        estimate=p[model][keep, col].mean(),
                        rate=y[key][keep].mean(),
                        baseline=ref[keep].mean(),
                        loss=err[keep].mean(),
                        min_without=min(leave),
                        max_without=max(leave),
                        **bootstrap(d, r[keep])(diff[keep]),
                    )
                )
        for name, mask in dict(
            bridge=near,
            other=t["other_site"],
            none=~near,
            pack=t["same"] >= 2,
            bridge_go=near & t["run"],
            bridge_wait=near & ~t["run"],
            empty_go=~near & t["run"],
            empty_wait=~near & ~t["run"],
            target50=p["target"][:, 0] >= 0.50,
            site50=p["site"][:, 0] >= 0.50,
            target60=p["target"][:, 0] >= 0.60,
            access60=p["access"][:, 0] >= 0.60,
            access50=p["access"][:, 0] >= 0.50,
            site60=p["site"][:, 0] >= 0.60,
        ).items():
            ix = np.flatnonzero(keep & mask)
            ix = ix[np.unique(seq[ix], return_index=True)[1]]
            if len(ix) < 10:
                continue
            hit = y["plant"][ix]
            wait = t["delay"][ix[hit]]
            rows.append(
                dict(
                    score="arrival",
                    scope=scope,
                    model=name,
                    n=len(ix),
                    hit=hit.sum(),
                    rate=hit.mean(),
                    miss=(~hit).sum(),
                    lead=np.median(wait) if hit.any() else np.nan,
                    win=y["win"][ix].mean(),
                    death=y["death"][ix].mean(),
                    distance=t["dist"][ix].mean(),
                    estimate=p["access" if name.startswith("access") else "target"][ix, 0].mean(),
                    baseline=p["site"][ix, 0].mean(),
                    **bootstrap(d, r[ix])(hit - p["site"][ix, 0]),
                )
            )
    for name, logic in dict(
        hit=y["plant"] & y["win"], miss=~y["plant"] & ~y["win"], no_plant=~y["plant"] & y["win"]
    ).items():
        idx = np.flatnonzero(outside & near & a & logic & middle & ~t["selfkill"] & (t["since"] >= 64))
        if len(idx):
            u = idx[np.argmax(p["target"][idx, 0] - p["site"][idx, 0])]
            print(
                "route",
                name,
                r[u],
                maps[u],
                d["round"].iloc[r[u]],
                d.seconds.iloc[r[u]],
                t["c"][u],
                t["j"][u],
                t["since"][u],
                t["dist"][u],
                t["same"][u],
                t["advance"][u],
                t["delay"][u],
                t["stop"][u],
                p["site"][u, 0],
                p["target"][u, 0],
                p["access"][u, 0],
            )


def matching(d, t, y, rows):
    r = t["r"]
    groups = d.iloc[r].reset_index(drop=True).groupby(["series", "demo"]).indices
    bridge = t["bridge"]
    go = t["run"]
    cue = t["now"]

    def gap(arr, a, b):
        return abs(arr[a].astype(float) - arr[b].astype(float))

    for name, m in dict(bridge=bridge, advance=go, retreat=t["away"], cue=cue).items():
        use = ~t["zone"] & (t["count"] >= 2)
        pairs = []
        for idx in groups.values():
            pos = idx[use[idx] & m[idx]]
            neg = idx[use[idx] & ~m[idx]]
            a, b = pos[:, None], neg[None, :]
            ok = (t["seq"][a] != t["seq"][b]) & (t["site"][a] == t["site"][b])
            ok &= (gap(t["time"], a, b) <= 0.30) & (gap(t["dist"], a, b) <= 350)
            ok &= (gap(t["count"], a, b) <= 1) & (gap(t["foe"], a, b) <= 1)
            if name != "bridge":
                ok &= bridge[a] == bridge[b]
            else:
                ok &= go[a] == go[b]
            x, z = np.where(ok)
            a, b = pos[x], neg[z]
            cost = sum(
                gap(t[key], a, b) / scale
                for key, scale in dict(
                    time=0.3, dist=350, count=1, foe=1, health=1, own_gear=6000, since=320, active_trade=1
                ).items()
            )
            seen = set()
            for j in np.argsort(cost, kind="stable"):
                if a[j] not in seen and b[j] not in seen:
                    pairs.append((a[j], b[j]))
                    seen.update([a[j], b[j]])
        a, b = np.array(pairs).T
        ci = bootstrap(d, r[a])
        for key, val in y.items():
            rows.append(
                dict(
                    score="paired",
                    scope=name,
                    task=key,
                    n=len(a),
                    rate=val[a].mean(),
                    other=val[b].mean(),
                    distance=gap(t["dist"], a, b).mean(),
                    **ci(val[a].astype(float) - val[b]),
                )
            )


def policy(d, t, y, p, rows):
    r = t["r"]
    seq = t["seq"]
    for group, mask in dict(outside=~t["zone"], trade=~t["zone"] & t["active_trade"]).items():
        rnd, first = np.unique(seq[mask], return_index=True)
        anchor = r[mask][first]
        ci = bootstrap(d, anchor)
        for threshold in (0.5, 0.6):
            alerts = {}
            for model in ("target", "site", "access"):
                chosen = np.flatnonzero(mask & (p[model][:, 0] >= threshold))
                select = chosen[np.unique(seq[chosen], return_index=True)[1]]
                alarm = np.full(len(rnd), -1)
                alarm[np.searchsorted(rnd, seq[select])] = select
                assert (seq[alarm[alarm >= 0]] == rnd[alarm >= 0]).all()
                alerts[model] = alarm
                ok = y["plant"][select]
                later = (~ok) & np.isfinite(t["delay"][select])
                no = (~ok) & ~later
                win = y["win"][select]
                assert len(ok) == (ok.sum() + later.sum() + no.sum())
                rows.append(
                    dict(
                        score="breakdown",
                        scope=group,
                        model=model,
                        task=str(threshold),
                        n=len(select),
                        rounds=len(rnd),
                        hit=ok.sum(),
                        miss=(~ok).sum(),
                        rate=ok.mean(),
                        win=win.mean(),
                        converted=(win & ok).sum(),
                        lost_after=((~win) & ok).sum(),
                        later=later.sum(),
                        no_plant_win=(no & win).sum(),
                        no_plant_loss=(no & ~win).sum(),
                        **ci(((alarm >= 0) & y["plant"][alarm.clip(min=0)]).astype(float)),
                    )
                )
            base = alerts["site"]
            for model in ("target", "access"):
                alt = alerts[model]
                both = (base >= 0) & (alt >= 0)
                for tag, val in dict(hit=y["plant"], miss=~y["plant"]).items():
                    a = (alt >= 0) & val[alt.clip(min=0)]
                    b = (base >= 0) & val[base.clip(min=0)]
                    rows.append(
                        dict(
                            score="paired_call",
                            scope=group,
                            model=model,
                            ref="site",
                            task=tag + str(threshold),
                            n=len(rnd),
                            rate=a.mean(),
                            other=b.mean(),
                            added=(a & ~b).sum(),
                            removed=(b & ~a).sum(),
                            common=both.sum(),
                            earlier=(both & (r[alt] < r[base])).sum(),
                            later=(both & (r[alt] > r[base])).sum(),
                            **ci(a.astype(float) - b),
                        )
                    )


def main():
    d, h = development()[:2]
    t, x, m = design(d, h)
    y = targets(d, t)
    rows = []
    p = compare(d, t, x, m, y, rows)
    rates(d, t, y, p, rows)
    personal(d, t, y, rows)
    arrival(d, t, y, p, rows)
    matching(d, t, y, rows)
    policy(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "groveview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()

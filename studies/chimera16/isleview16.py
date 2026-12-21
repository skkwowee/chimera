"""Personal loud cues and friendly response in development replays.

Each living preplant observer gets a forecast of a unique first incoming
gun damage source over ticks 1..192 without a different teammate hurting
that source by gun in the following 1..64 ticks. Earlier round ends count
as no reply. Report full reply-window support as well. Calls select first
per player-round satisfying each rule, lead conditional on success, instant
<=16 and delayed >=64 ticks. Rates keep repeated clocks. Support rows alone
condition on an observed strike to diagnose the reply factor. Full and near
are conditional models fitted on training strikes with live allies, applied
prospectively at ordinary pauses. Solo players receive zero reply probability.
All ridge refits exclude test teams, map and event. Positive gains favor
the named model. Series resampling intervals are exploratory, pointwise
and conditional on fits.

A loud cue is the last retained nonstep player_sound per emitter within
each half second with radius >=800, interpolated receiver in range and no
corresponding friendly activity in that 125ms bin. Anonymous potential
audibility, no assertion of actual hearing. Source rows audit same-emitter
coincidences over the last second at exact tick or +/-1 tick (other).
Types may overlap. No unseen enemy positions or emitter identities enter
player predictors. Assume team telemetry and scoreboard. Step and quiet
definitions inherited from bayview16. Loud is current (ages 0..31 ticks),
earlier is ages 32..63. Paired rows contrast earlier recipients with other
living teammates at same clock, equally weighting mixed team clocks. Change
uses >=20 degree net yaw rate after minus before that earlier interval.
Residual subtracts the step-based direct prediction.

Axis rows compare yaw error reduction over the last half second toward
a fixed point 700 units ahead of one living teammate firing in the prior
half second, measured at its end. Require within 800, observer did not fire
then, another living teammate did not fire then. Other uses the nonfiring
peer closest in range to the shooter-observer distance. Prior uses yaw
before that interval. Stable selects initial offset 30..150 degrees, prior
error change under 5 degrees and no shooter activity one bin earlier.
Conditioning on initial offset can inflate apparent improvements. Reaction
rows show rates of unanswered injury and gain column describes next-second
firing frequency. Association only, no attribution of intent or advice to
move closer."""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from coveview16 import identities
from defuseaudit16 import round_limits
from gapfresh16 import rotate
from groveview16 import clock
from history16 import OUT, development
from rotateroute16 import bootstrap


def sounds(d, h, r, i):
    n = len(i)
    sound = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 0]
    lookup = np.full((len(d), 10), -1)
    lookup[r, i] = np.arange(n)
    allbits = np.zeros((n, 16), bool)
    friend = np.zeros_like(allbits)
    small = np.zeros_like(allbits)
    friendly = np.zeros_like(allbits)
    for q in range(4):
        k, s = np.where(sound[:, 3 - q, :, 0] > 0)
        _, lag, radius, x, y, z = sound[k, 3 - q, s].T
        here = np.c_[x, y, z]
        assert (lag >= 0).all() and (lag < 32).all()
        f = lag[:, None, None] / 32
        pos = h[k, -1 - q, :, :3] * (1 - f) + h[k, -2 - q, :, :3] * f
        u, a = np.where(
            (lookup[k] >= 0)
            & (np.arange(10) != s[:, None])
            & (np.linalg.norm(pos - here[:, None], axis=2) <= radius[:, None])
        )
        row = lookup[k[u], a]
        team = s[u] // 5 == a // 5
        bin = q * 4 + lag[u].astype(int) // 8
        high = radius[u] >= 800
        allbits[row[high], bin[high]] = True
        friend[row[high & team], bin[high & team]] = True
        small[row[~high], bin[~high]] = True
        friendly[row[~high & team], bin[~high & team]] = True

    def pack(v):
        return v.reshape(n, 4, 4).sum(2)

    return pack(allbits), pack(friend), pack(allbits & ~friend), pack(small & ~friendly)


def labels(d, t):
    r, i = t["r"], t["i"]
    hits = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    inc = hits[r, :, i, 0]
    inc = np.where(inc > 0, inc, 999)
    lag = inc.min(1)
    src = inc.argmin(1)
    unique = (inc == lag[:, None]).sum(1) == 1
    hit = unique & (lag <= 192)
    log = np.load(OUT / "popfire-local.npz")["events"]
    keep = (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 4] == 1) & (log[:, 5] == 0) & (log[:, 6] > 0)
    log = log[keep]
    groups = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    low = np.full(groups.max() + 1, len(d))
    np.minimum.at(low, groups, np.arange(len(d)))
    tick = clock(d)[r]
    reply = np.full(len(i), 999, int)
    simultaneous = np.zeros(len(i), bool)
    for j in np.flatnonzero(hit):
        key = low[groups[r[j]]]
        a, b = np.searchsorted(log[:, 0], [key, key + 1])
        _, at, f, v = log[a:b, :4].T
        delta = at - tick[j] - lag[j]
        assert ((delta == 0) & (f == src[j]) & (v == i[j])).any()
        partner = (f != i[j]) & (f // 5 == i[j] // 5) & (v == src[j])
        simultaneous[j] = (partner & (delta == 0)).any()
        reply[j] = delta[partner & (delta > 0)].min(initial=999)
    early = lag <= 32
    help64 = reply <= 64
    none = hit & ~help64
    assert not (help64 & (t["count"] == 1)).any()
    death = np.load(OUT / "outcomes-local.npz")["when"][r, i]
    f = np.load(OUT / "nextfire-local.npy")[r, i]
    full = round_limits(d)[r] >= lag + 64
    return dict(
        hit=hit,
        none=none,
        help=help64,
        late=none & (lag >= 64),
        early=early,
        death=(death > 0) & (death <= 192),
        fire=(f > 0) & (f <= 64),
        win=d.win.to_numpy(bool)[r] == (i < 5),
    ), dict(lag=lag, reply=reply, simultaneous=simultaneous, death=death, full=full, tie=(lag <= 192) & ~unique)


def design(d, h):
    z = np.load(OUT / "bayview-local.npz")
    r, i = z["r"], z["i"]
    n = len(r)
    row = np.arange(n)
    lookup = np.full((len(d), 10), -1)
    lookup[r, i] = row
    mate = (i[:, None] // 5) * 5 + (i[:, None] + np.arange(1, 5)) % 5
    peers = lookup[r[:, None], mate]
    live = peers >= 0
    k = lookup[r, rotate(h[:, -1, :, 5] > 0)[r, i]]
    assert (k >= 0).all()

    def sumlive(v):
        return (v[peers] * live).sum(1)

    count = live.sum(1) + 1
    opp = (h[r, -1, :, 5] > 0).sum(1) - count
    now = h[r, -1, i]

    def gap(offset):
        pos = h[r, offset, i, :3]
        delta = h[r[:, None], offset, mate, :3] - pos[:, None]
        return np.where(live, np.linalg.norm(delta, axis=2), 9000)

    dist = gap(-1)
    closest = dist.min(1)
    old = gap(-2).min(1)
    prev = gap(-3).min(1)
    change = closest - old
    proximity = np.exp(-dist / 500) * live
    friend = proximity.max(1)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -9::2, i]
    assert (pose[:, :, 5] > 0).all()
    angle = abs(wrap(np.diff(pose[:, :, 3], axis=1)))
    movement = np.linalg.norm(np.diff(pose[:, :, :2], axis=1), axis=2)
    fast = movement >= 35
    still = movement < 15
    brake = fast[:, -2] & still[:, -1]
    turn = abs(wrap(pose[:, -1, 3] - pose[:, -3, 3]))
    gun = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, i]
    armed = (gun[:, 0] >= 4) & (gun[:, 1] > 0) & (gun[:, 2] == 0)
    counts = np.load(OUT / "fireclock-local.npz")["counts"][r, :, i]
    shot = counts[:, -1] > 0
    older = counts[:, -2] > 0
    near_shot = (shot[peers] & live & (dist < 800)).any(1)
    old_shot = (older[peers] & live & (gap(-2) < 800)).any(1)
    step = z["now"]
    prior = z["past"]
    quiet = z["quiet"]
    raw, team, signals, lower = sounds(d, h, r, i)
    loud = signals[:, 0] > 0
    earlier = signals[:, 1] > 0
    time = d.seconds.to_numpy()[r] / 100
    own = np.c_[
        np.ones(n),
        i < 5,
        time,
        time * time,
        count,
        opp,
        count == 1,
        opp == 1,
        now[:, 5:8] / [100, 100, 5000],
        gun[:, 1].clip(0, 30) / 30,
        armed,
        gun[:, 2] > 0,
        now[:, 11],
        abs(now[:, 4]) / 45,
        quiet,
        shot,
        older,
        now[:, 5] < h[r, -2, i, 5],
        h[r, -2, i, 5] < h[r, -3, i, 5],
        movement / 60,
        angle / 45,
        turn / 90,
        brake,
        still[:, -1],
        fast[:, -1],
        fast[:, -2],
        abs(now[:, 2]) / 1000,
    ]
    squad = np.c_[
        friend,
        proximity.sum(1),
        change.clip(-125, 125) / 125,
        (old - prev).clip(-125, 125) / 125,
        sumlive(~quiet),
        sumlive(shot),
        sumlive(older),
        sumlive(armed),
        sumlive(now[:, 5]) / 500,
        (proximity * armed[peers]).max(1),
        (proximity * shot[peers]).max(1),
        near_shot,
        old_shot,
    ]
    steps = np.c_[
        step, prior, step & quiet, step & shot, sumlive(step), sumlive(prior), (step[peers] * proximity).max(1)
    ]
    heard = np.c_[sumlive(loud) + loud, sumlive(earlier) + earlier, sumlive(lower[:, 0] > 0) + (lower[:, 0] > 0)]

    def sound(u):
        return np.c_[u[:, :2], u[:, 0] > 0, u[:, 1] > 0, (u[:, 0] > 0) & quiet, (u[:, 0] > 0) & step]

    def react(tone):
        return np.c_[
            tone * brake,
            tone * (turn >= 20),
            tone * (change > 65),
            tone * (change < -65),
            tone * shot,
            tone * fast[:, -1],
        ]

    blocks = dict(
        own=own,
        squad=squad,
        steps=steps,
        heard=heard,
        tone=sound(signals),
        peer=sound(signals[k]),
        old=sound(signals[:, 2:]),
        low=sound(lower),
        raw=np.c_[raw[:, :2], team[:, :2]],
        react=react(earlier),
        wrong=react(earlier[k]),
        lag=react(signals[:, 2] > 0),
        ally=react(old_shot),
    )
    names = dict(own=["own"], squad=["own", "squad"], steps=["own", "squad", "steps"])
    common = names["steps"] + ["heard"]
    names["total"] = common
    for key in ["tone", "peer", "old", "low", "raw"]:
        names[key] = common + [key]
    for key in ["react", "wrong", "lag", "ally"]:
        names[key] = names["tone"] + [key]
    m = 0
    cols = {}
    for key, v in blocks.items():
        cols[key] = np.arange(m, m + v.shape[1])
        m += v.shape[1]
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    forms = {key: np.concatenate([cols[k] for k in values]) for key, values in names.items()}
    return (
        dict(
            r=r,
            i=i,
            count=count,
            loud=loud,
            earlier=earlier,
            step=step,
            quiet=quiet,
            closest=closest,
            change=change,
            turn=turn,
            brake=brake,
            prior_turn=abs(wrap(pose[:, 2, 3] - pose[:, 0, 3])),
            old_shot=old_shot,
            near_shot=near_shot,
            prior_brake=fast[:, 0] & still[:, 1],
            old_run=fast[:, 0],
            run=fast[:, 2],
            shot=shot,
            older=older,
            armed=armed,
            peer=k,
            low=lower[:, 0] > 0,
            friend=friend,
            shared=sumlive(loud) > 0,
            behind=(change > 65),
            active_team=sumlive(~quiet) > 0,
        ),
        x,
        forms,
    )


def model(d, t, x, forms, y, rows):
    r = t["r"]
    p = fit(d, r, x / 2, np.column_stack(list(y.values())), forms)
    m = t["count"] >= 2
    small = np.c_[
        np.ones(len(r)) * 4,
        t["count"],
        t["armed"],
        ~t["quiet"],
        t["friend"],
        t["closest"] <= 300,
        t["closest"] > 600,
        t["near_shot"],
        t["old_shot"],
        np.clip(t["change"] / 125, -1, 1),
        t["loud"],
        t["step"],
        t["active_team"],
    ]
    b = identities(
        d,
        r,
        small,
        dict(base=np.arange(4), near=np.arange(7), full=np.arange(small.shape[1])),
        y["help"].astype(float),
        y["hit"] & m,
    )
    b = {key: val.clip(0, 1) * m for key, val in b.items()}
    hit = p["tone"][:, 0]
    for name, scope in dict(
        all=r >= 0,
        quiet=t["quiet"],
        active=~t["quiet"],
        loud=t["loud"],
        earlier=t["earlier"],
        solo=t["loud"] & ~t["step"],
        ally=t["old_shot"],
        any=t["earlier"] | t["old_shot"],
        T=t["i"] < 5,
        CT=t["i"] >= 5,
    ).items():
        ci = bootstrap(d, r[scope])
        for j, (key, label) in enumerate(y.items()):
            if key not in ("none", "hit", "late", "win", "fire") and name != "all":
                continue
            err = {k: (val[scope, j] - label[scope]) ** 2 for k, val in p.items()}
            for a, ref in [
                ("squad", "own"),
                ("steps", "squad"),
                ("total", "steps"),
                ("tone", "total"),
                ("tone", "peer"),
                ("tone", "old"),
                ("tone", "low"),
                ("tone", "raw"),
                ("react", "tone"),
                ("react", "wrong"),
                ("react", "lag"),
                ("ally", "tone"),
            ]:
                rows.append(
                    dict(
                        score="brier",
                        scope=name,
                        task=key,
                        model=a,
                        ref=ref,
                        n=scope.sum(),
                        rate=label[scope].mean(),
                        estimate=p[a][scope, j].mean(),
                        loss=err[a].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[a]),
                    )
                )
        preds = {k: hit * (1 - v) for k, v in b.items()}
        preds.update(direct=p["tone"][:, 1], step=p["steps"][:, 1], personal=p["react"][:, 1])
        for task, values, truth, mask in [
            ("risk", preds, y["none"], scope),
            ("reply", b, y["help"], scope & y["hit"] & m),
        ]:
            if mask.sum() < 25:
                continue
            ci2 = bootstrap(d, r[mask])
            err = {k: (z[mask] - truth[mask]) ** 2 for k, z in values.items()}
            for a, ref in [
                ("full", "near"),
                ("near", "base"),
                ("full", "direct"),
                ("full", "step"),
                ("full", "personal"),
            ]:
                if ref not in err:
                    continue
                rows.append(
                    dict(
                        score="factor",
                        scope=name,
                        task=task,
                        model=a,
                        ref=ref,
                        n=mask.sum(),
                        rate=truth[mask].mean(),
                        estimate=values[a][mask].mean(),
                        loss=err[a].mean(),
                        baseline=err[ref].mean(),
                        **ci2(err[ref] - err[a]),
                    )
                )
    return dict(
        hit=hit,
        reply=b["full"],
        risk=hit * (1 - b["full"]),
        direct=p["tone"][:, 1],
        step_risk=p["steps"][:, 1],
        react=p["react"][:, 1],
    )


def cards(d, t, y, q, v, rows):
    r, i = t["r"], t["i"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    loud = t["loud"]
    prev = t["earlier"]
    for scope, mask in dict(
        all=r >= 0,
        quiet=t["quiet"],
        active=~t["quiet"],
        support=t["count"] >= 2,
        loud=loud,
        earlier=prev,
        ally=t["old_shot"],
    ).items():
        for label, m in dict(
            any=r >= 0,
            loud=loud,
            prior=prev,
            pure=loud & ~t["step"],
            fresh=loud & ~prev,
            shared=loud & t["shared"],
            solo=loud & ~t["shared"],
            steps=t["step"],
            both=loud & t["step"],
            turn=prev & (t["turn"] >= 20),
            steady=prev & (t["turn"] < 10),
            stop=prev & t["brake"],
            no_brake=prev & t["run"] & ~t["brake"],
            reopen=t["old_shot"] & (t["turn"] >= 20),
            join=t["old_shot"] & t["shot"],
            wait=t["old_shot"] & ~t["shot"],
            separating=prev & (t["change"] > 65),
            closing=prev & (t["change"] < -65),
            alone=t["count"] == 1,
            risk10=v["risk"] >= 0.10,
            risk20=v["risk"] >= 0.2,
            risk30=v["risk"] >= 0.3,
            direct20=v["direct"] >= 0.2,
            step20=v["step_risk"] >= 0.2,
        ).items():
            use = mask & m
            k = np.flatnonzero(use)
            if len(k) < 20:
                continue
            a = k[np.unique(seq[k], return_index=True)[1]]
            for what, j in dict(call=a, rate=k).items():
                ok = y["none"][j]
                lag = q["lag"][j[ok]]
                rows.append(
                    dict(
                        score=what,
                        scope=scope,
                        model=label,
                        n=len(j),
                        opportunity=np.unique(seq[mask]).size,
                        rate=ok.mean(),
                        estimate=v["risk"][j].mean(),
                        correct=ok.sum(),
                        false=len(j) - ok.sum(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        instant=(lag <= 16).sum(),
                        delayed=(lag >= 64).sum(),
                        full=(ok & q["full"][j]).sum(),
                        death=y["death"][j].sum(),
                        struck=y["hit"][j].sum(),
                        help=y["help"][j].sum(),
                        win=y["win"][j].mean(),
                        **bootstrap(d, r[j])(ok.astype(float)),
                    )
                )


def audit(d, h, t, y, q, v, rows):
    # This section compares source ticks for coverage only. No emitter
    # identity, event class or matching flag enters an observer predictor.
    r, i = t["r"], t["i"]
    pre = np.unique(r)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    index = np.full(seq.max() + 1, len(d))
    np.minimum.at(index, seq, np.arange(len(d)))
    tick = clock(d)
    e = np.load(OUT / "popfire-local.npz")["events"]

    def encode(a, b, c):
        return (a.astype(np.int64) * 100000000 + b) * 10 + c

    nonstep = np.load(OUT / "demosound-local.npz")["events"][pre, -2:, :, 0]
    k, j, s = np.where(nonstep[:, :, :, 0] > 0)
    lag = ((1 - j) * 32 + nonstep[k, j, s, 1]).astype(int)
    radius = nonstep[k, j, s, 2]
    uid = encode(index[seq[pre[k]]], tick[pre[k]] - lag, s)
    for name, ev, col in [
        ("gun", (e[:, 5] == 2) & (e[:, 4] == 1), 2),
        ("other_fire", (e[:, 5] == 2) & (e[:, 4] != 1), 2),
        ("injury", e[:, 5] == 0, 3),
        ("death", e[:, 5] == 1, 3),
        ("step", e[:, 5] == 3, 2),
    ]:
        ev &= e[:, col] >= 0
        other = encode(e[ev, 0], e[ev, 1], e[ev, col])
        for scope, m in dict(high=radius >= 800, low=radius < 800).items():
            same = np.isin(uid[m], other)
            adj = same | np.isin(uid[m] - 10, other) | np.isin(uid[m] + 10, other)
            rows.append(
                dict(
                    score="source",
                    scope=scope,
                    task=name,
                    n=m.sum(),
                    correct=same.sum(),
                    rate=same.mean(),
                    other=adj.mean(),
                )
            )
    # Within-team contrasts around the prior half-second. No own shots,
    # HP decline or potential enemy sight in either half for quiet.
    p = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -13::2, i]
    turn = abs(wrap(p[:, -1, 3] - p[:, -3, 3])) >= 20
    before = abs(wrap(p[:, 2, 3] - p[:, 0, 3])) >= 20
    shot = np.load(OUT / "fireclock-local.npz")["counts"][r, :, i]
    change = t["change"]
    team = 2 * r + i // 5
    k = t["earlier"]
    for scope, m in dict(
        all=r >= 0, quiet=t["quiet"], no_step=~t["step"], isolated=~t["loud"], same_step=t["step"], ally=t["old_shot"]
    ).items():
        a = m & k
        b = m & ~k
        left = np.bincount(team[a], minlength=2 * len(d))
        right = np.bincount(team[b], minlength=2 * len(d))
        ok = (left * right) > 0
        if ok.sum() < 15:
            continue
        ci = bootstrap(d, np.flatnonzero(ok) // 2)

        def mean(mask, num, val, ok=ok):
            return np.bincount(team[mask], val[mask].astype(float), minlength=2 * len(d))[ok] / num[ok]

        for name, u in dict(
            turn=turn,
            prior_turn=before,
            change=turn.astype(float) - before,
            shot=t["shot"],
            shot_before=shot[:, 1] > 0,
            shot_change=t["shot"].astype(float) - (shot[:, 1] > 0),
            close=change < -65,
            open=change > 65,
            brake=t["brake"],
            hit=y["hit"],
            none=y["none"],
            help=y["help"],
            late=y["late"],
            residual=y["none"] - v["step_risk"],
            fire=y["fire"],
        ).items():
            first = mean(a, left, u)
            second = mean(b, right, u)
            rows.append(
                dict(
                    score="paired",
                    scope=scope,
                    task=name,
                    n=ok.sum(),
                    rate=first.mean(),
                    other=second.mean(),
                    **ci(first - second),
                )
            )


def axis(d, h, t, y, q, v, rows):
    r, i = t["r"], t["i"]
    f = np.load(OUT / "fireclock-local.npz")["counts"][:, :, :]
    active = (h[r, -1, :, 5] > 0) & (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None])
    burst = active & (f[r, 2] > 0)
    shot = burst.argmax(1)
    alt = active & ~burst
    gap = np.linalg.norm(h[r, -2, i, :3] - h[r, -2, shot, :3], axis=1)
    keep = (burst.sum(1) == 1) & alt.any(1) & (gap <= 800) & ~t["older"]
    ix = np.flatnonzero(keep)
    a, b, j = r[ix], i[ix], shot[ix]
    candidate = np.linalg.norm(h[a, -2, :, :3] - h[a, -2, b, None, :3], axis=2)
    k = np.where(alt[ix], abs(candidate - gap[ix, None]), np.inf).argmin(1)
    src = h[a, -2, b, :2]

    def angle(slot, dist):
        theta = np.deg2rad(h[a, -2, slot, 3])
        pos = h[a, -2, slot, :2] + dist * np.column_stack([np.cos(theta), np.sin(theta)])
        delta = pos - src
        heading = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
        diff = abs(wrap(h[a[:, None], np.arange(-4, 0), b[:, None], 3] - heading[:, None]))
        return diff

    real = angle(j, 700)
    before = real[:, 0] - real[:, 1]
    after = real[:, 2] - real[:, 3]
    rotated = angle(j, -700)
    another = angle(k, 700)
    body = angle(j, 0)
    same = (real[:, 2] >= 30) & (real[:, 2] <= 150)
    fresh = f[a, 1, j] == 0
    for name, mask in dict(
        all=a >= 0,
        quiet=t["quiet"][ix],
        fresh=fresh,
        offset=same,
        loud=t["earlier"][ix],
        step=t["step"][ix],
        stable=fresh & (abs(before) < 5) & same,
    ).items():
        if mask.sum() < 15:
            continue
        ci = bootstrap(d, a[mask])
        for ref, score in dict(
            prior=before,
            reverse=rotated[:, 2] - rotated[:, 3],
            other=another[:, 2] - another[:, 3],
            body=body[:, 2] - body[:, 3],
        ).items():
            rows.append(
                dict(
                    score="axis",
                    scope=name,
                    ref=ref,
                    n=mask.sum(),
                    rate=after[mask].mean(),
                    other=score[mask].mean(),
                    **ci((after - score)[mask]),
                )
            )
    # Predictive test conditional on current aim and prior motion.
    now = h[a, -1, b]
    speed = np.linalg.norm(h[a, -2, b, :2] - now[:, :2], axis=1)
    state = np.c_[
        np.ones(len(a)),
        gap[ix] / 600,
        t["count"][ix],
        t["armed"][ix],
        now[:, 5] / 100,
        t["step"][ix],
        t["earlier"][ix],
        t["loud"][ix],
        t["quiet"][ix],
        t["shot"][ix],
        t["near_shot"][ix],
        t["turn"][ix] / 45,
        speed / 125,
        vzero(real[:, 3]),
        vzero(body[:, 3]),
        fresh,
    ]

    def block(g):
        return np.c_[g.clip(-90, 90) / 45, g >= 20, g <= -20]

    extras = np.c_[
        block(after), block(before), block(another[:, 2] - another[:, 3]), block(rotated[:, 2] - rotated[:, 3])
    ]
    col = state.shape[1]
    forms = {"state": np.arange(col)}
    for u, key in enumerate(("actual", "prior", "other", "reverse")):
        forms[key] = np.r_[forms["state"], col + 3 * u : col + 3 * u + 3]
    targets = np.column_stack([y[key][ix] for key in ("none", "hit", "fire", "win", "help")])
    pred = fit(d, a, np.c_[state, extras], targets, forms)
    ci = bootstrap(d, a)
    for u, task in enumerate(("none", "hit", "fire", "win", "help")):
        err = {key: (score[:, u] - targets[:, u]) ** 2 for key, score in pred.items()}
        for ref in ["state", "prior", "other", "reverse"]:
            rows.append(
                dict(
                    score="turn",
                    scope="all",
                    task=task,
                    ref=ref,
                    n=len(ix),
                    loss=err["actual"].mean(),
                    baseline=err[ref].mean(),
                    **ci(err[ref] - err["actual"]),
                )
            )
    for name, mask in dict(toward=after >= 20, away=after <= -20, steady=abs(after) < 5).items():
        u = ix[mask]
        rows.append(
            dict(
                score="reaction",
                scope=name,
                n=len(u),
                rate=y["none"][u].mean(),
                estimate=v["risk"][u].mean(),
                win=y["win"][u].mean(),
                death=y["death"][u].sum(),
                struck=y["hit"][u].sum(),
                help=y["help"][u].sum(),
                **bootstrap(d, r[u])(y["fire"][u].astype(float)),
            )
        )


def vzero(v):
    return np.c_[v / 90, np.exp(-v / 15)]


def support(d, t, y, q, v, rows):
    near = t["closest"] <= 300
    far = t["closest"] > 600
    eligible = y["hit"] & (t["count"] >= 2)
    for scope, m in dict(
        all=eligible,
        full=eligible & q["full"],
        loud=eligible & t["loud"],
        earlier=eligible & t["earlier"],
        quiet=eligible & t["quiet"],
        steps=eligible & t["step"],
        moving_apart=eligible & (t["change"] > 65),
        closing=eligible & (t["change"] < -65),
        trio=eligible & (t["count"] == 3),
    ).items():
        for name, g in dict(near=near, middle=~(near | far), far=far).items():
            ix = np.flatnonzero(m & g)
            if len(ix) < 20:
                continue
            vals = y["help"][ix]
            rows.append(
                dict(
                    score="support",
                    scope=scope,
                    model=name,
                    n=len(ix),
                    correct=vals.sum(),
                    rate=vals.mean(),
                    estimate=v["reply"][ix].mean(),
                    death=y["death"][ix].sum(),
                    win=y["win"][ix].mean(),
                    full=q["full"][ix].sum(),
                    same_tick=q["simultaneous"][ix].sum(),
                    **bootstrap(d, t["r"][ix])(vals.astype(float)),
                )
            )


def main():
    d, h = development()[:2]
    t, x, forms = design(d, h)
    y, q = labels(d, t)
    rows = []
    v = model(d, t, x, forms, y, rows)
    np.savez_compressed(OUT / "isleview-local.npz", **{k: u for k, u in t.items() if k != "peer"}, **v)
    support(d, t, y, q, v, rows)
    cards(d, t, y, q, v, rows)
    audit(d, h, t, y, q, v, rows)
    axis(d, h, t, y, q, v, rows)
    pd.DataFrame(rows).to_csv(OUT / "isleview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()

"""Prehnite. Does an approaching player run into two waiting guns?

Development spectator only. Monazite quiet preplant pauses. At least two
alive per side and no gun or opposing HP on ticks -63..0. Consider each
living player within 1100 units of at least one living opponent. Do not
condition on future activity or survival. A player is a candidate once
per clock and both teams count. Multiple players can share a fight.

Primary fixed before fitting. Strict summed Brier for the candidate
taking the first opposing gun hit, inflicting it, or neither. Require
the first gun hit involving this player by +192 and no gunfire or
opposing HP anywhere in +1..63. Tied first edges, early action and no
hit count as neither. Test Joint vs Guard. Guard knows the strongest
individual rival signals, including projected exposure, utility, both
players' motions and readiness, recent aim changes, steps and range.
Joint adds second threats, cross angles and alignment after common
candidate step cues. The same player's position can expose them to
several different teammates on the opposite side.

Attribute a common report when two opponents could register the same
candidate's step in the same eight-tick bin in -47..-16. Use radius
1100 at 8 Hz interpolated positions. Suppress bins where another ally
of the listening player also steps nearby. Aim is horizontal error to
the candidate frozen at -16. Measure the change in the final 16 ticks.
An aligned listener ends within 25 degrees. Turn requires improvement
of at least 12 degrees. No proof of perception, coordination or intent.
The additional tags use spectator knowledge of who emitted a step.

Cross omits common steps from Joint. Floor replaces shared packets by
whether the candidate moved at least 18 units per eight ticks and each
guard was within range. Shift moves the packet 32 ticks earlier. Prior
substitutes pre-packet rotation for response. Decoy changes the extra
source to the nearest live teammate of the candidate. Reverse reverses
the projections for second threats only. Sightlines, smoke, hearing,
arrival and position extrapolations are approximate opportunities.

Holdout fits use demo sufficient statistics. Strict excludes map, event
and both teams. Teams allows common maps. Maps holds out maps only.
Estimate quiet probabilities in two stages and use training quiet
rows for the remaining conditional labels, except for the no-lead labels.
Multiply estimates at inference. Ridge 45 with unpenalized intercept.
Clip and normalize mutually exclusive alternatives. Positive gain
reduces Brier. Paired 95% whole-series bootstrap at fixed predictions.
Secondary analyses exploratory without multiplicity adjustment.
Assist adds pressure from another ally against the same threatening
opponent. Swap cycles links over living rival slots preserving coverage
marginals. Fixed freezes projection only for the helper link. Retreat
reverses it. These follow-up models test support on the same clocks.

First requires the primary lead. Raw has none. Death is loss by +320
or round end, Double requires two opponents damage this player by +192,
Exposed requires at least one outgoing gun hit from a common listener
before the candidate lands any. Punish is taking first and dying to
that shooter by +320. Trade also requires a teammate killing that
shooter in the next 128 ticks by +320. Win is own round win, no lead.
Lost and Doubled omit the lead constraint on Death and Double. Taken
means the first attacker kills the candidate by +192 without requiring
global lead. Answered requires Taken plus any ally killing that attacker
by gun strictly later within 128 ticks. Untraded is the complement
within Taken. Lone and Returning apply the full one-second lead to
Untraded and Answered. Round end stops observation. Response/answered reports
the conditional rate on Taken, other model rows keep all players.
Exposed mechanically requires a shared report, not an independent test.
Support additionally matches distance to nearest allied player,
shared gun readiness and projected line. Aligned contrasts dual with
two aligned guards in range but no common packet. Descriptive rows compare
two aligned guards to one after a common packet. Match cell means with
overlap weighting using side, heading, gear, range and movement. Alert
thresholds apply at first crossing per round with one named candidate,
suffix 100 tunes volume retrospectively, lead in seconds for correct
alerts. Example slots start at 1, absent deaths 999, 64 ticks/second.
"""

import numpy as np
import pandas as pd
from bastnasiteview16 import wrap
from dioptasecue16 import strata
from garnetcue16 import stats
from history16 import OUT
from monazitecue16 import load
from onyxcue16 import alerts
from peonycue16 import slot
from varisciteview16 import ridge


def packets(u, pos):
    tick = u["tick"][::2]
    r = u["r"][::2]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 5] == 3) & (ev[:, 2] >= 0)]
    left, right = np.searchsorted(ev[:, 0], [r, r + 1])
    n = right - left
    row = np.repeat(np.arange(len(n)), n)
    idx = np.arange(len(row)) + (right - n.cumsum())[row]
    lag = ev[idx, 1] - tick[row]
    m = (lag >= -79) & (lag <= 0)
    row, src, lag = row[m], ev[idx[m], 2], lag[m]
    at = 16 + lag // 8
    part = ((lag % 8) / 8).astype("f")[:, None, None]
    p = (1 - part) * pos[row, at, :, :3] + part * pos[row, np.minimum(16, at + 1), :, :3]
    peers = np.arange(10)
    ally = src[:, None] // 5 == peers // 5
    near = (np.linalg.norm(p - p[np.arange(len(src)), src, None], axis=2) <= 1100) & (src[:, None] != peers)
    group = (lag + 79) // 8
    key = (10 * row + group)[:, None] * 10 + peers
    blocked = np.bincount(key[near & ally], minlength=100 * len(n)) > 0
    take, who = np.where(near & ~ally & ~blocked[key])
    result = np.zeros((len(n), 10, 10, 10), bool)
    result[row[take], src[take], who, group[take]] = True
    return result


def cohort():
    u, f = load()
    a, t = np.where(f["state"][:, :, 0].reshape(-1, 10, 5).max(2) >= np.exp(-1100 / 900))
    row = 2 * a
    q = np.arange(len(a))
    g = (1 - t[:, None] // 5) * 5 + np.arange(5)
    live = u["live"][row[:, None], g]
    assert (live.sum(1) >= 2).all()
    assert u["live"][row, t].all()
    side = t[:, None] // 5 == np.arange(10) // 5
    ally = side & u["live"][row] & (t[:, None] != np.arange(10))
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[u["absolute"][::2]]
    for i in range(1, 17):
        mask = u["live"][::2] & (pos[:, i, :, 5] <= 0)
        pos[:, i][mask] = pos[:, i - 1][mask]
    assert (pos[a, -11, t, 5] > 0).all()
    spacing = np.linalg.norm(pos[a, -1, :, :3] - pos[a, -1, t, None, :3], axis=2)
    mate = np.where(ally, spacing, 1e6).argmin(1)
    pack = packets(u, pos)
    emit = pack[a[:, None], t[:, None], g] & live[:, :, None]
    decoy = pack[a[:, None], mate[:, None], g] & live[:, :, None]
    own = u["damage"][row[:, None], 5 * t[:, None] + g % 5]
    foe = u["damage"][row[:, None], 5 * g + t[:, None] % 5]
    event = np.c_[foe, own]
    lag = event.min(1)
    raw = (lag <= 192) & ((event == lag[:, None]).sum(1) == 1)
    idx = event.argmin(1)
    other = g[q, idx % 5]
    hurt = raw & (idx < 5)
    trade = u["kill"][row, other, t]
    ret = u["kill"][row, :, other]
    answered = (ally & (ret > trade[:, None]) & (ret <= trade[:, None] + 128) & (ret <= 320)).any(1)
    lead = u["lead"][row]
    died = u["death"][row, t]
    win = u["win"][row + t // 5]
    assert np.all(lead[raw] <= lag[raw])
    assert np.all(foe[~live] > 192)
    y = dict(
        first=np.c_[hurt, raw & ~hurt],
        raw=np.c_[hurt, raw & ~hurt],
        death=died <= 320,
        double=(foe <= 192).sum(1) >= 2,
        punish=hurt & (trade <= 320),
        trade=hurt & (trade <= 320) & answered,
        win=win,
        lost=died <= 320,
        doubled=(foe <= 192).sum(1) >= 2,
        taken=hurt & (trade <= 192),
        answered=hurt & (trade <= 192) & answered,
        untraded=hurt & (trade <= 192) & ~answered,
    )
    y.update(lone=y["untraded"], returning=y["answered"])
    assert np.array_equal(y["taken"], y["lone"] | y["returning"])
    frame = u["frame"].iloc[row].reset_index(drop=True)
    z = dict(
        r=u["r"][row],
        tick=u["tick"][row],
        frame=frame,
        group=u["group"][row],
        folds=u["folds"],
        q=q,
        a=a,
        row=row,
        t=t,
        g=g,
        other=other,
        hurt=hurt,
        lag=lag,
        raw=raw,
        lead=lead,
        dead=died,
        kill=trade,
        foe=foe,
        own=own,
        shots=u["shot"][row, t],
        y=y,
        heard=emit,
        decoy=decoy,
        live=live,
        ally=ally,
        win=win,
    )
    print("cohort", len(a), len(np.unique(a)), (raw & (lead >= 64)).sum(), flush=True)
    return z, u, f, pos


def design(z, u, f, pos):
    q, a, t, g, l = [z[k] for k in ("q", "a", "t", "g", "live")]
    r = a[:, None]
    target = t[:, None]
    link = g * 5 + target % 5
    pair = np.minimum(target, g) * 5 + np.maximum(target, g) - 5
    s = f["state"][r, link]
    cue = f["cue"][r, link]
    side = f["side"][r, link]
    route = f["x"][r, pair]
    forward = f["forward"][r, link]
    near = s[:, :, 0]
    assert np.array_equal(near > 0, l)
    equip = s[:, :, 16]
    angle = s[:, :, 2]
    guard = s[:, :, 3]
    rows = z["row"]
    snap = u["snap"][rows]
    live = u["live"][rows]
    mine = t[:, None] // 5 == np.arange(10) // 5

    def rank(x):
        return np.where(l, x, 0).max(1)

    def bank(*arr):
        return np.column_stack(arr).astype("f")

    def best(*arr):
        return bank(*[rank(x) for x in arr])

    def resource(m):
        use = m & live
        return bank(
            use.sum(1),
            (snap[:, :, 5] * use).sum(1) / 100,
            (snap[:, :, 6] * use).sum(1) / 100,
            (snap[:, :, 7] * use).sum(1) / 5000,
        )

    all_edges = f["state"][:, :25]
    pressure = f["x"][:, :, [2, 3, 4, 5, 8]].max(1)
    global_state = bank(
        np.ones(len(q)),
        t < 5,
        z["frame"].seconds.to_numpy() / 100,
        resource(mine),
        resource(~mine),
        pressure[a],
        all_edges[:, :, 9:11].max((1, 2))[a],
        (all_edges[:, :, 0] * np.maximum(all_edges[:, :, 2], all_edges[:, :, 3])).max(1)[a],
        np.minimum(-u["history"][rows], 512) / 512,
    )
    # Actual action or lead never enters the features.
    geom = bank(
        global_state,
        best(*[s[:, :, j] for j in range(26)]),
        best(*[side[:, :, j] for j in range(7)]),
        best(*[cue[:, :, j] for j in (4, 5)]),
        best(*[route[:, :, j] for j in range(10)]),
        best(*[forward[:, :, j] for j in range(8)]),
        best(
            route[:, :, 2] * angle,
            route[:, :, 2] * guard,
            route[:, :, 2] * near,
            route[:, :, 4] * near,
            equip * angle * route[:, :, 2],
            s[:, :, 17] * guard * route[:, :, 2],
            angle * side[:, :, 2],
            guard * side[:, :, 3],
        ),
        np.log1p(30 * rank(route[:, :, 4])),
        np.log1p(30 * rank(route[:, :, 2] * angle)),
        np.log1p(30 * rank(route[:, :, 2] * guard)),
    )

    # All azimuths for one window use a single stationary target bearing.
    def rotate(j):
        diff = pos[r, j, target, :2] - pos[r, j, g, :2]
        bearing = np.degrees(np.arctan2(diff[:, :, 1], diff[:, :, 0]))
        pre = np.abs(wrap(bearing - pos[r, j, g, 3]))
        post = np.abs(wrap(bearing - pos[r, j + 2, g, 3]))
        change = (pre - post).clip(-35, 35) / 35
        return post, change, np.exp(-post / 20)

    error, turn, lock = rotate(-3)
    _, old_turn, old_lock = rotate(-11)
    vec = pos[r, -1, g, :2] - pos[r, -1, target, :2]
    unit = vec / np.linalg.norm(vec, axis=2, keepdims=True).clip(min=1)
    velocity = pos[r, -1, g, :2] - pos[r, -3, g, :2]
    approach = -(unit * velocity).sum(2) / 62.5
    body = pos[a, -1, t, :2] - pos[a, -3, t, :2]
    advance = (unit * body[:, None, :]).sum(2) / 62.5
    stride = np.linalg.norm(np.diff(pos[a, -11:, t, :2], axis=1), axis=2)
    target_run = stride >= 18
    fast = np.linalg.norm(velocity, axis=2) / 62.5
    before = z["heard"][:, :, :4]
    main = z["heard"][:, :, 4:8]
    signal = main.any(2)
    marked = signal & (error <= 25)
    swing = (turn >= 12 / 35) & marked
    base = bank(
        geom,
        stride.mean(1) / 32,
        target_run.mean(1),
        target_run[:, 4:8].any(1),
        target_run[:, 8:].any(1),
        best(
            lock,
            old_lock,
            turn,
            old_turn,
            lock * near,
            turn * lock,
            turn * angle,
            fast,
            advance,
            approach,
            near * advance,
            near * approach,
            signal,
            before.any(2),
            z["heard"][:, :, 8:].any(2),
            signal * angle,
            signal * lock,
            signal * turn,
            marked,
            swing,
        ),
    )
    # Maximum joint opportunity over unordered guard pairs, from
    # different physical bearings to the same target.
    b, c = np.triu_indices(5, 1)
    valid = l[:, b] & l[:, c]
    arc = ((1 - (unit[:, b] * unit[:, c]).sum(2)) / 2).clip(0, 1)
    distance = np.exp(-np.linalg.norm(vec[:, b] - vec[:, c], axis=2) / 700)

    def peak(v):
        return np.where(valid, v, 0).max(1)

    def both(x):
        return np.minimum(x[:, b], x[:, c])

    def either(x):
        return np.maximum(x[:, b], x[:, c])

    def second(*x):
        return bank(*[peak(both(v)) for v in x])

    def measure(proj, move):
        path = proj[:, :, 2]
        lane = move[:, :, 1]
        likely = near * (0.3 + 0.7 * angle) * (0.4 + 0.6 * equip)
        danger = (likely + angle * path + 0.4 * lane * equip) * l
        return bank(
            second(
                near,
                angle,
                near * angle,
                guard,
                likely,
                lane,
                path,
                danger,
                proj[:, :, 4],
                proj[:, :, 8],
                s[:, :, 9],
                s[:, :, 13],
                side[:, :, 2],
                approach,
                advance,
                lock,
                turn,
                fast,
            ),
            peak(both(danger) * arc),
            peak(both(danger) * distance),
            peak(both(near) * arc),
            peak(both(lock) * arc),
            peak(both(lane) * arc),
            peak(both(danger) * (1 - either(guard))),
            peak(both(danger) * either(advance)),
            danger.sum(1),
        )

    cross = measure(route, forward)
    reverse = measure(f["back"][r, pair], f["reverse"][r, link])

    def coupling(pack, response, aligned):
        agree = (pack[:, b] & pack[:, c]).any(2) & valid
        w = agree.astype("f")
        aim = aligned * equip
        change = response.clip(min=0)
        hold = aim * (1 - np.abs(response))
        watch = aim * change
        active = aligned >= np.exp(-25 / 20)
        return bank(
            agree.any(1),
            agree.sum(1) / 4,
            peak(w * arc),
            peak(w * distance),
            peak(w * both(near)),
            peak(w * both(aim)),
            peak(w * both(aim) * arc),
            peak(w * both(hold)),
            peak(w * both(watch)),
            peak(w * both(active)),
            peak(w * either(active) * (~both(active))),
            peak(w * either(change)),
            peak(w * both(active) * either(change)),
            peak(w * both(active) * both(change)),
            peak(w * both(aim) * either(route[:, :, 2])),
            peak(w * both(aim) * either(advance)),
            peak(w * np.maximum(watch[:, b] * hold[:, c], watch[:, c] * hold[:, b])),
        )

    # Speed-only proxy samples the same four bins as nearby reports.
    pseudo = np.stack(
        [np.linalg.norm(pos[r, j, g, :3] - pos[r, j, target, :3], axis=2) <= 1100 for j in range(-6, -2)], 2
    )
    common = (main[:, b] & main[:, c]).any(2) & valid
    involved = (common[:, :, None] & ((np.arange(5) == b[:, None]) | (np.arange(5) == c[:, None]))).any(1)
    count = (marked & involved).sum(1)
    exact = (common & both(marked)).any(1)
    exposed = ((z["foe"] <= z["lag"][:, None]) & involved).any(1)
    z["y"]["exposed"] = z["hurt"] & exposed
    z.update(
        count=count,
        common=common.any(1),
        dual=exact,
        turn=(common & both(marked) & either(swing)).any(1),
        active=target_run[:, 4:8].any(1),
        moving=np.linalg.norm(body, axis=1) > 31.25,
        ready=rank(s[:, :, 17]) > 0,
        closest=rank(near) > np.exp(-550 / 900),
        prime=rank(angle) > 0.3,
        aim=rank(guard) > 0.3,
        aligned=marked,
        error=error,
        rotation=turn * 35,
        hidden=~s[:, :, 13:15].any((1, 2)),
        involved=involved,
    )
    packet = coupling(main, turn, lock)
    forms = dict(
        guard=base,
        cross=bank(base, cross),
        joint=bank(base, cross, packet),
        reverse=bank(base, reverse, packet),
        shift=bank(base, cross, coupling(before, turn, lock)),
        prior=bank(base, cross, coupling(main, old_turn, old_lock)),
        decoy=bank(base, cross, coupling(z["decoy"][:, :, 4:8], turn, lock)),
        floor=bank(base, cross, coupling(pseudo & target_run[:, None, 4:8], turn, lock)),
        bare=geom,
    )
    # Exploratory second stage. On each guard, look for *another* live
    # teammate of the threatened player in position to shoot that guard.
    # Use the same ranges, bearings and route bank regardless of whether
    # either eventually fights. Rotate the link but keep marginal support.
    helpers = 5 * (target // 5) + (target + np.arange(1, 5)) % 5
    ok = live[q[:, None], helpers]
    assert np.array_equal(ok.sum(1), z["ally"].sum(1))
    assert np.array_equal(ok, z["ally"][q[:, None], helpers])
    assert (ok.sum(1) > 0).all()
    assert np.all(helpers != target)
    corr = np.arange(5)
    choices = (corr[None, :, None] != corr[None, None, :]) & l[:, None, :]
    shift = np.where(choices, (corr[None, None, :] - corr[None, :, None]) % 5, 10).argmin(2)
    # Cycle strictly through living rivals. Sum and max are unchanged.
    peer = np.where(l, shift, corr)
    assert (np.sort(peer, axis=1) == corr).all()
    dist_ally = np.linalg.norm(pos[r, -1, helpers, :3] - pos[r, -1, target, :3], axis=2)
    closest = np.where(ok, dist_ally, 1e6).min(1)
    ally_step = pos[r, -1, helpers, :2] - pos[r, -3, helpers, :2]
    along = (body[:, None, :] * ally_step).sum(2) / 3906.25
    support = bank(
        np.exp(-closest / 450),
        (ok & (dist_ally < 600)).sum(1),
        (ok * along).max(1),
        (ok * np.exp(-dist_ally / 450) * along).max(1),
    )
    threat = (
        near * (0.35 + 0.65 * angle) * (0.4 + 0.6 * equip) + angle * route[:, :, 2] + 0.4 * forward[:, :, 1] * equip
    ) * l
    v = g[:, :, None]
    e = helpers[:, None, :]
    opponent = v % 5 + 5 * e
    ix = (a[:, None, None], opponent)
    unordered = np.minimum(v, e) * 5 + np.maximum(v, e) - 5
    valid_link = l[:, :, None] & ok[:, None, :]

    def pick(col):
        return f["state"][ix + (col,)]

    rival = pick(0)
    accuracy = pick(2)
    prepared = pick(16)
    side_probe = f["side"][ix + (0,)]

    def assist(mode):
        # Each arm uses the same number of scores. Freeze substitutes
        # the instantaneous potential view for forward projections.
        line = pick(9) if mode == "fixed" else f["back" if mode == "retreat" else "x"][a[:, None, None], unordered, 2]
        linked = np.exp(-dist_ally / 700)[:, None, :] * rival * valid_link
        orient = accuracy * (0.25 + 0.75 * prepared)
        cover = (
            valid_link * (0.35 * rival * orient + 0.35 * orient * line + 0.15 * prepared * side_probe + 0.15 * linked)
        ).max(2)
        proximity = linked.max(2)
        available = (valid_link * prepared * line).max(2)
        if mode == "swap":
            old = cover
            cover = cover[q[:, None], peer]
            proximity = proximity[q[:, None], peer]
            available = available[q[:, None], peer]
            assert np.allclose(old.max(1), cover.max(1))
        near_support = (involved * cover).max(1)
        double_cover = both(cover)
        at_risk = threat * (1 - cover)
        return bank(
            support,
            rank(cover),
            rank(proximity),
            rank(available),
            cover.sum(1),
            rank(threat * cover),
            rank(at_risk),
            rank(threat * available),
            rank(threat * proximity),
            peak(both(threat) * double_cover),
            peak(both(at_risk)),
            peak(both(at_risk) * arc),
            peak(both(threat) * either(cover)),
            peak(common * both(cover)),
            peak(common * either(cover)),
            peak(common * both(active_mark) * either(cover)),
            peak(common * both(active_mark) * both(cover)),
            near_support,
            near_support * z["dual"],
        )

    active_mark = error <= 25
    control = valid & (pseudo[:, b] & pseudo[:, c]).any(2) & both(active_mark)
    z.update(
        escort=closest < 600,
        silent=control.any(1) & ~z["common"],
        broad_pair=peak(control * both(equip)) > 0,
        broad_path=peak(control * either(route[:, :, 2])) > 0,
        ready_pair=peak(common * both(equip)) > 0,
        kinem=peak(common * either(route[:, :, 2])) > 0,
    )
    for mode in ["assist", "swap", "fixed", "retreat"]:
        forms[mode] = bank(forms["joint"], assist(mode))
    print("guard", len(q), z["common"].sum(), exact.sum(), z["turn"].sum(), flush=True)
    return forms


def forecast(z, forms):
    labels = z["y"]
    full = z["q"] >= 0
    half = z["lead"] >= 32
    calm = z["lead"] >= 64
    raw = labels["raw"]
    # The opponent that inflicts first damage might be outside the two
    # aligned guards. Never use those realized identities for prediction.
    direct = ["win", "lost", "doubled", "taken", "answered", "untraded"]
    names = [k for k in labels if k not in ["first", "raw"] + direct]
    outputs = np.column_stack([raw] + [labels[k] for k in names])
    truth = {k: v if k in ["raw"] + direct else v & (calm[:, None] if v.ndim == 2 else calm) for k, v in labels.items()}
    truth.update(quiet=calm, hurt=truth["first"][:, 0], met=truth["first"].any(1))
    bank = {s: {} for s in z["folds"]}
    for name, f in forms.items():
        assert np.isfinite(f).all()
        x = np.ascontiguousarray(f, dtype=float)

        def run(t, sel, x=x):
            return ridge(x, t.astype(float), sel, z["group"], z["folds"], 45, True)

        intro = run(np.column_stack([half, labels["win"], raw] + [labels[k] for k in direct[1:]]), full)
        guard = run(calm[:, None], half)
        later = run(outputs, calm)
        for split, d in bank.items():
            start = intro[split].clip(0.0001, 0.9999)
            pace = guard[split][:, 0].clip(0.0001, 0.9999)
            q = start[:, 0] * pace
            p = q[:, None] * later[split].clip(0.0001, 0.9999)
            first = p[:, :2].copy()
            first /= np.maximum(first.sum(1) / q, 1)[:, None]
            early = start[:, 2:4]
            early /= np.maximum(early.sum(1), 1)[:, None]
            d[name] = dict(first=first, quiet=q, win=start[:, 1], raw=early, hurt=first[:, 0], met=first.sum(1))
            d[name].update({key: p[:, 2 + j] for j, key in enumerate(names)})
            d[name].update({key: start[:, 4 + j] for j, key in enumerate(direct[1:])})
    return truth, bank


def losses(p, y):
    e = p - y
    if p.ndim == 2:
        return (e**2).sum(1) + e.sum(1) ** 2
    return e**2


def evaluate(z, truth, bank):
    tests = [("joint", "guard"), ("joint", "cross"), ("cross", "guard"), ("guard", "bare")]
    extensions = [("assist", name) for name in ("joint", "swap", "fixed", "retreat")]
    tests.extend(("joint", name) for name in ("reverse", "shift", "prior", "decoy", "floor"))
    selected = dict(all=z["q"] >= 0, common=z["common"], two=z["dual"], hidden=z["hidden"])
    rows = []
    for split, bank0 in bank.items():
        for test, y in truth.items():
            if split != "strict" and test not in (
                "first",
                "raw",
                "win",
                "death",
                "double",
                "punish",
                "taken",
                "answered",
                "untraded",
                "lost",
                "doubled",
                "lone",
                "returning",
            ):
                continue
            delta = {k: losses(b[test], y) for k, b in bank0.items()}
            for group, m in selected.items():
                if group != "all" and (
                    split != "strict" or test not in ("first", "win", "quiet", "raw", "death", "double")
                ):
                    continue
                for model, ref in tests + extensions:
                    if (
                        test
                        not in ("first", "raw", "win", "quiet", "death", "lone", "returning", "untraded", "answered")
                        or split != "strict"
                    ) and (model, ref) not in tests[:4] + extensions[:2]:
                        continue
                    if group != "all" and (model, ref) not in tests[:3]:
                        continue
                    event = y[m].sum()
                    gap = delta[ref][m] - delta[model][m]
                    rows.append(
                        dict(
                            test=test,
                            subset=group,
                            split=split,
                            model=model,
                            ref=ref,
                            n=m.sum(),
                            events=event,
                            rate=event / m.sum(),
                            expected=bank0[model][test][m].sum() / m.sum(),
                            err=delta[model][m].mean(),
                            prev=delta[ref][m].mean(),
                            gain=gap.mean(),
                            **stats(z["frame"][m], gap),
                        )
                    )
    return rows


def diagnostic(z, truth, d):
    # Opponents cover a common candidate before anyone fires. Distinguish
    # a held crossfire from convergent turns. Do both guards contribute?
    rows = []
    both = z["dual"]
    one = z["common"] & (z["count"] == 1)
    hold = both & ~z["turn"]
    where = dict(
        any=z["common"],
        both=both,
        one=one,
        none=z["common"] & (z["count"] == 0),
        held=hold,
        turned=z["turn"],
        quiet_both=both & (z["lead"] >= 64),
        quiet_one=one & (z["lead"] >= 64),
    )
    observed = dict(
        shot=z["hurt"],
        hurt=truth["hurt"],
        fast=z["lead"] < 64,
        living=z["dead"] > 320,
        won=z["win"],
        multiple=z["y"]["double"],
        involved=(z["hurt"] & z["y"]["exposed"]),
        finish=z["y"]["punish"],
        trade=z["y"]["trade"],
        contact=z["raw"],
        majority=(z["foe"] <= 192).sum(1) >= (z["own"] <= 192).sum(1) + 1,
    )
    for group, pick in where.items():
        for name, v in observed.items():
            row = dict(
                split="descriptive",
                model="common",
                test=name,
                subset=group,
                n=pick.sum(),
                events=v[pick].sum(),
                rate=v[pick].mean(),
            )
            if name in ("hurt", "shot", "contact", "won") and not group.startswith("quiet_"):
                reference = dict(
                    hurt=d["guard"]["hurt"],
                    shot=d["guard"]["raw"][:, 0],
                    contact=d["guard"]["raw"].sum(1),
                    won=d["guard"]["win"],
                )[name]
                gap = v[pick] - reference[pick]
                row.update(
                    ref="guard", expected=reference[pick].mean(), gain=gap.mean(), **stats(z["frame"][pick], gap)
                )
            rows.append(row)
    # Hold target side, current readiness, nearest opponent distance,
    # fastest movement cue interval and target's present facing fixed.
    simple = np.c_[z["ready"], z["t"] < 5, z["closest"], z["aim"], z["moving"], z["active"]]
    strict = np.c_[simple, z["prime"], z["hidden"]]
    for label, idx, condition in [("joint", both | one, both), ("rotate", both, z["turn"])]:
        for group, x in [("position", simple), ("current", strict)]:
            ix = np.flatnonzero(idx)
            tmp = strata(z, ix, x[ix], observed, [(label, condition)])
            for row in tmp:
                row.update(subset=group, ref="single" if label == "joint" else "hold")
            rows.extend(tmp)
    # How many of the first losses go unanswered over a complete
    # two-second game window? Early round endings end observation.
    for tag, mask in [
        ("dual", both),
        ("solo", one),
        ("guarded", both & z["escort"]),
        ("isolated", both & ~z["escort"]),
    ]:
        for key in ("taken", "untraded", "answered"):
            pick = mask & truth["taken"] if key == "answered" else mask
            if not pick.any():
                continue
            y = truth[key][pick]
            rows.append(
                dict(
                    split="descriptive",
                    model="response",
                    test=key,
                    subset=tag,
                    n=pick.sum(),
                    events=y.sum(),
                    rate=y.mean(),
                )
            )
    # Compare identical pre-action strata for proximity to an ally,
    # projected appearance and competing shooters. No future filters.
    richer = np.c_[strict, z["escort"], z["ready_pair"], z["kinem"]]
    eligible = np.flatnonzero(both | one)
    detail = observed | {k: truth[k] for k in ["answered", "untraded", "taken"]}
    for row in strata(z, eligible, richer[eligible], detail, [("duo", both)]):
        row.update(ref="single", subset="support")
        rows.append(row)
    # Distinct exposure control: guards in range and both aligned
    # without requiring a common step. Match ready and projected line.
    physical = np.c_[strict, z["escort"], z["broad_pair"], z["broad_path"]]
    eligible = np.flatnonzero(both | z["silent"])
    for row in strata(z, eligible, physical[eligible], detail, [("duo", both)]):
        row.update(ref="no_common", subset="aligned")
        rows.append(row)
    return rows


def show(z, p, base, i, tag):
    m = z["frame"].iloc[i]
    watch = np.flatnonzero(z["involved"][i])
    guards = z["g"][i, watch]
    print(
        tag,
        m.demo,
        m["round"],
        m.seconds,
        "idx",
        z["r"][i],
        z["tick"][i],
        slot(z["t"][i]),
        "foes",
        [slot(s) for s in guards],
        "bearing",
        np.round(z["error"][i, watch]).astype(int).tolist(),
        "change",
        np.round(z["rotation"][i, watch]).astype(int).tolist(),
        "step bins",
        z["heard"][i, watch, 4:8].astype(int).tolist(),
        "in",
        z["foe"][i, watch].tolist(),
        "out",
        z["own"][i, watch].tolist(),
        "forecast",
        round(p[i], 4),
        round(base[i], 4),
        "lead",
        z["lead"][i],
        "shot",
        z["shots"][i],
        "first",
        slot(z["other"][i]) if z["raw"][i] else "-",
        "when",
        z["lag"][i],
        "died",
        z["dead"][i],
        "won",
        z["win"][i],
        flush=True,
    )


def review(z, d, truth):
    rows = []
    q = z["q"]
    for key in ("guard", "joint", "cross", "assist", "swap"):
        for test in ("hurt", "met", "death", "lone", "returning", "untraded", "answered"):
            if key == "swap" and test in ("hurt", "met", "death"):
                continue
            if key == "cross" and test not in ("hurt", "met", "death"):
                continue
            p = d[key][test]
            y = truth[test]
            base = d["guard"][test]
            for label, keep in [("alert", q >= 0), ("packet", z["common"]), ("two", z["dual"])]:
                if label != "alert" and test != "hurt":
                    continue
                top = np.zeros(1 + z["r"].max())
                np.maximum.at(top, z["r"][keep], p[keep])
                budget = np.partition(top, -100)[-100]
                for threshold in [0.05, 0.1, 0.15, 0.2, budget]:
                    if threshold <= 0:
                        continue
                    ix = alerts(z, 0, keep & (p >= threshold), p)
                    if len(ix) < 10:
                        continue
                    positive = ix[y[ix]]
                    row = dict(
                        test=test,
                        split="strict",
                        model=key,
                        subset=label + ("100" if threshold == budget else ""),
                        n=len(ix),
                        events=len(positive),
                        rate=y[ix].mean(),
                        expected=p[ix].mean(),
                        threshold=threshold,
                        early=(z["lead"][ix] < 64).sum(),
                        hurt=truth["hurt"][ix].sum(),
                        met=truth["met"][ix].sum(),
                        died=truth["death"][ix].sum(),
                        double=truth["double"][ix].sum(),
                        traded=truth["trade"][ix].sum(),
                    )
                    if len(positive):
                        row["lead"] = np.median(z["lead"][positive].clip(max=321)) / 64
                        if test != "death":
                            row["damage"] = np.median(z["lag"][positive]) / 64
                    rows.append(row)
                    if key == "assist" and threshold == budget and test in ("returning", "lone"):
                        choice = positive[np.argsort((d["swap"][test] - p)[positive])]
                        if len(choice):
                            show(z, p, d["swap"][test], choice[0], test)
                    if key == "joint" and label == "two" and threshold == budget:
                        order = ix[np.argsort(-p[ix])]
                        for tag, condition in [
                            ("turned", y & z["turn"]),
                            ("double", y & truth["double"]),
                            ("single", y & truth["punish"]),
                            ("wrong", truth["first"][:, 1]),
                            ("fast", (z["lead"] < 64) & z["hurt"]),
                        ]:
                            for i in order[condition[order]][:1]:
                                show(z, p, base, i, tag)
    return rows


def main():
    z, u, f, pos = cohort()
    forms = design(z, u, f, pos)
    del u, f, pos
    truth, bank = forecast(z, forms)
    rows = evaluate(z, truth, bank)
    rows.extend(diagnostic(z, truth, bank["strict"]))
    rows.extend(review(z, bank["strict"], truth))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "prehnitecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            (table.model == "joint") & (table.test == "first") & (table.subset == "all"),
            ["split", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

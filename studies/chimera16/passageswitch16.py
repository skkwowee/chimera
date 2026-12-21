"""Observable split pressure, direction and opposing-site plants (development).

At an anchor with a T carrier, >=2 CTs and no plant, define focus as the
larger summed exp(-route/1200) of all living Ts. A contrary plant is a
completed plant elsewhere in 15 or 30s. Non-plants (including early round
end) are negatives. Static radar regions are estimates. This is a spectator
test, not evidence of a called fake, a mistake, or of player perception.

Score CT progress toward focus over the next two seconds, using the
same displacement, progress, advantage and jump checks as rotateroute16.
A counter-direction move requires this shift and an opposite plant after
two seconds within 30. Death/round end before endpoint is a non-shift.
The future only enters labels or explicitly descriptive checks. Shift
means >=150 units of displacement and directed progress, at least 175
more than toward the other site. Late labels use a route-jump guard.
A previous departure requires >=400 route units away from the alternative
and toward focus since the previous eligible same-carrier sample (5–10s).
The carrier turn flag compares nearer sites across those same two poses.
It does not imply that either site was ever the intended target.

Three = summed Brier across no plant, focus, other. Other = binary Brier
for the opposite site on every eligible snapshot. Site hit counts apply
only conditional on an actual timely plant. Alert rows score the first
threshold crossing outside the carrier zone per round. Move models
separate plant probability from site conditional on planting. Joint
models share one coefficient vector across both sites, using one row
per site, then cap summed plant probability at one. Coupled keeps the
shared event forecast but scales the joint site ratio by that probability.
Wrong rotates the carrier to a living teammate, if any. Earlier replaces
current two-second flow by the earlier one-second portion. Only development
demos are used. For each series/map withhold both teams, event and map.
Resample whole series at fixed predictions. Positive gain = reduced error
or (CT, site-only) increased hit rate. For tied CT ranks credit the
fraction shifting. Quiet CTs traversed under 60 units in the last second.
Cue ranks reuse current-distance gunfire, step-radius and sight opportunity
from rotateroute16 weighted toward focus. Prior CT departure and observed
round outcomes are descriptive, never counterfactual. Exploratory comparisons.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from pressplant16 import targets_and_last
from rotatecall16 import anchors
from rotateroute16 import cues, outcome
from scipy.special import expit
from social16 import peer_index
from startcover16 import bootstrap


def prepare(d, h):
    r = anchors(h)
    with np.load(OUT / "radargrid-local.npz") as z:
        live = z["live"][r]
        grid = z["dist"][r]
        nav = z["nav"][r]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, :, :, 0].astype(bool)
    np.testing.assert_array_equal(live, h[r, -1, :, 5] > 0)
    assert (inv[:, -1].sum(1) == 1).all()
    c = inv[:, -1].argmax(1)
    assert (c < 5).all()
    n = len(r)
    a = np.arange(n)
    near = (np.exp(-grid[:, :, -1, :5, 0] / 1200) * live[:, None, :5]).sum(2)
    focus = near.argmax(1)
    margin = abs(near[:, 0] - near[:, 1])
    order = np.c_[focus, 1 - focus]
    grid = grid[a[:, None], order]
    nav = nav[a[:, None], order]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, c].astype(bool)
    delay, site, *_ = targets_and_last(d, h, r, inv)
    assert (delay > 0).all()
    i, k = np.where(live[:, 5:])
    j = k + 5
    moved = outcome(d, h, r, i, j, focus, grid, nav)[0]
    shift = np.zeros((n, 5), bool)
    shift[i, k] = moved
    route = grid[..., 0]
    carrier = route[a, :, -1, c]
    split = carrier[:, 0] > carrier[:, 1]
    # Find the most recent prior sampled anchor for the very same round.
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    oo = np.lexsort((sec, rd))
    prev = np.zeros(n, int)
    prev[oo[1:]] = oo[:-1]
    prior = (rd == rd[prev]) & (sec > sec[prev]) & (sec - sec[prev] <= 10) & (c == c[prev])
    oldnear = (route[prev, :, -1, c].argmin(1) ^ focus[prev]) == focus
    turn = prior & oldnear & split
    toward = ((route[a, 1, 0, c] - route[a, 1, -1, c]) >= 125) & ((route[a, 0, -1, c] - route[a, 0, 0, c]) >= 80)
    past = route[prev, :, -1, 5:]
    past = past[a[:, None], (focus != focus[prev])[:, None] ^ np.arange(2)]
    closing = past - route[:, :, -1, 5:]
    gap = prior[:, None] & live[:, 5:] & (closing[:, 0] >= 400) & (closing[:, 1] <= -400)
    exits = (closing >= 400) & (closing[:, ::-1] <= -400) & live[:, None, 5:] & prior[:, None, None]
    vacancy = exits[:, ::-1].sum(2)
    np.testing.assert_array_equal(vacancy[:, 1], gap.sum(1))
    stride = np.linalg.norm(np.diff(h[r, -3:, 5:, :3], axis=1), axis=3).sum(1)
    quiet = (stride < 60) & live[:, 5:]
    return dict(
        quiet=quiet,
        win=d.win.to_numpy()[r],
        vacancy=vacancy,
        gap=gap,
        r=r,
        c=c,
        live=live,
        route=route,
        focus=focus,
        margin=margin,
        zone=zone,
        delay=delay,
        other=site != focus,
        shift=shift,
        split=split,
        turn=turn,
        toward=toward,
        prev=prev,
        prior=prior,
        rd=rd,
        sec=sec,
    )


def features(d, h, p):
    r, c, live, route, sec = (p[v] for v in ("r", "c", "live", "route", "sec"))
    a = np.arange(len(r))
    x = h[r, -1]
    team = live & (np.arange(10) < 5)
    ct = live & ~team
    weight = np.exp(-route[:, :, -1] / 1200) * live[:, None]
    t = (weight * team[:, None]).sum(2)
    g = (weight * ct[:, None]).sum(2)
    lead = (weight * team[:, None]).max(2)
    back = (weight * ct[:, None]).max(2)
    near = np.exp(-np.linalg.norm(x[:, 5:, None, :3] - x[:, None, :5, :3], axis=3) / 800) * live[:, None, :5]
    (cue, _), _ = cues(h, r, live, route, near)

    # Future CT movement labels are never used for either predictor.
    def mass(z):
        return (weight * z[:, None]).sum(2)

    fire = np.load(OUT / "fireclock-local.npz")["counts"][r].any(1) & live
    hp = mass(x[:, :, 5] * (team.astype(float) - ct))
    guns = mass(fire & team)
    defense = mass(fire & ct)

    def contrast(*v):
        return np.column_stack([z[:, 1] - z[:, 0] for z in v])

    def access(u):
        dist = route[a, :, -1, u]
        return dist, np.exp(-dist / 650)

    peer = peer_index(live)[a, c]
    bomb, q = access(c)
    alt, b = access(peer)
    basic = contrast(t, g, lead, back, hp)

    def with_bomb(d, v):
        return contrast(d, v, v**2, t * v, g * v)

    held = with_bomb(bomb, q)

    def change(start, stop):
        delta = ((route[:, :, start] - route[:, :, stop]) / 250).clip(-1, 1) * live[:, None]
        z = (delta * team[:, None]).sum(2)
        shift = (delta * ct[:, None]).sum(2)
        off = delta[a, :, c]
        rival = delta[a, :, peer]
        return contrast(z, shift), contrast(off, q * off), contrast(rival, q * rival), np.c_[z, shift, off, q * off]

    group, own, rotated, macro = change(-3, -1)
    before, old, _, _ = change(-5, -3)
    movement = np.c_[basic, held, group, own]
    activity = contrast(guns, defense)
    forms = dict(
        pressure=basic,
        carrier=np.c_[basic, held],
        wrong_carrier=np.c_[basic, with_bomb(alt, b)],
        move=movement,
        wrong_motion=np.c_[basic, held, group, rotated],
        earlier=np.c_[basic, held, before, old],
        fire=np.c_[movement, activity],
    )
    count = live.reshape(len(r), 2, 5).sum(2)
    state = np.c_[
        sec,
        (sec - 70).clip(0),
        (sec - 95).clip(0),
        count,
        count[:, 0] - count[:, 1],
        t,
        g,
        lead,
        back,
        hp,
        bomb,
        q,
        q**2,
        t * q,
        g * q,
        p["zone"],
        macro,
        guns,
        defense,
    ]
    assert np.isfinite(state).all()
    # CT movement ranking rules from same-clock distance and prior movement.
    history = route[:, :, :, 5:]
    advance = (history[:, :, 0] - history[:, :, -1]).clip(-500, 500)
    recent = (history[:, :, -3] - history[:, :, -1]).clip(-250, 250)
    latest = (history[:, :, -2] - history[:, :, -1]).clip(-125, 125)
    loc = history[:, :, -1]

    def trend(z):
        return z[:, 0] - 0.5 * z[:, 1]

    prior = trend(advance - recent)
    drift = trend(recent)
    rank = dict(
        closest=-loc[:, 0],
        farthest=loc[:, 0],
        prior=prior,
        drift=drift,
        last=trend(latest),
        step=cue[:, :, 1],
        gun=cue[:, :, 3],
        sight=cue[:, :, 5],
    )
    return state, forms, rank


def binary(train, target, test, symmetric=False):
    # L2 logit using only fold-local scales. Conditional site predictors
    # see site differences without intercept, equivalent to mirrored pairs.
    assert target.any() and not target.all()
    if symmetric:
        mu = 0
        scale = np.sqrt((train**2).mean(0)).clip(min=0.00001)
    else:
        mu = train.mean(0)
        scale = train.std(0).clip(min=0.00001)
    x = (train - mu) / scale
    z = (test - mu) / scale
    if not symmetric:
        x = np.c_[np.ones(len(x)), x]
        z = np.c_[np.ones(len(z)), z]
    c = np.zeros(x.shape[1])
    reg = np.eye(len(c)) * 25
    if not symmetric:
        reg[0, 0] = 0
    for _ in range(40):
        est = expit(x @ c)
        grad = x.T @ (est - target) + reg @ c
        if abs(grad).max() < 0.000001:
            break
        h = x.T @ ((est * (1 - est))[:, None] * x) + reg
        c -= np.linalg.solve(h, grad)
    else:
        raise RuntimeError("logistic fit did not converge")
    return expit(z @ c)


def fit(state, forms, p, groups, horizon):
    happened = p["delay"] <= horizon
    event = np.full(len(state), np.nan)
    direction = {k: np.full(len(state), np.nan) for k in forms}
    for train, test in groups:
        assert np.isnan(event[test]).all()
        event[test] = binary(state[train], happened[train], state[test])
        observed = train & happened
        for key, x in forms.items():
            direction[key][test] = binary(x[observed], p["other"][observed], x[test], True)
    direction["focus"] = np.zeros(len(event))
    direction["closest"] = p["split"].astype(float)
    assert np.isfinite(event).all() and all(np.isfinite(x).all() for x in direction.values())
    return happened, event, direction


def choose(p, mask):
    choose = np.flatnonzero(mask)
    order = np.lexsort((p["sec"][choose], p["rd"][choose]))
    result = np.zeros(len(mask), bool)
    result[choose[order][np.unique(p["rd"][choose[order]], return_index=True)[1]]] = True
    return result


def direct(p, state, groups, horizon, mode):
    # Joint site fit with shared coefficients. Both ordered site rows of
    # each anchor are assigned to the same split.
    r, c, live, z = (p[k] for k in ["r", "c", "live", "route"])
    n = len(r)
    a = np.arange(n)
    if mode == "wrong":
        c = peer_index(live)[a, c]
    meter = z[a, :, -1, c]
    near = np.exp(-meter / 900)
    rush = ((z[a, :, 0, c] - meter) / 500).clip(-1, 1)
    disp = ((z[a, :, -2, c] - meter) / 125).clip(-1, 1)
    w = np.exp(-z[:, :, -1] / 1200) * live[:, None]
    t = w[:, :, :5].sum(2)
    g = w[:, :, 5:].sum(2)
    old = z[p["prev"], :, -1, c]
    old = old[a[:, None], (p["focus"] != p["focus"][p["prev"]])[:, None] ^ np.arange(2)]
    change = ((old - meter) / 1250).clip(-1, 1) * p["prior"][:, None]
    flow = ((z[:, :, 0] - z[:, :, -1]) / 500).clip(-1, 1) * live[:, None]
    if mode == "earlier":
        rush = ((z[a, :, 0, c] - z[a, :, -3, c]) / 250).clip(-1, 1)
        disp = ((z[a, :, -4, c] - z[a, :, -3, c]) / 125).clip(-1, 1)
        flow = ((z[:, :, 0] - z[:, :, -3]) / 250).clip(-1, 1) * live[:, None]
    clock = 115 - p["sec"][:, None]
    slack = expit((clock - 3.2 - meter / 225) / 3)
    x = np.stack(
        [
            meter,
            near,
            near**2,
            rush,
            rush * near,
            disp,
            change,
            slack,
            t,
            g,
            t - g,
            t * near,
            g * near,
            t[:, ::-1],
            g[:, ::-1],
            near[:, ::-1],
            (flow[:, :, :5] * w[:, :, :5]).sum(2),
            (flow[:, :, 5:] * w[:, :, 5:]).sum(2),
        ],
        axis=2,
    )
    if mode in ("vacancy", "control"):
        loss = p["vacancy"] if mode == "vacancy" else p["vacancy"][:, ::-1]
        x = np.concatenate([x, loss[:, :, None], (loss * near)[:, :, None]], axis=2)
    if mode == "static":
        x = x[:, :, [0, 1, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15]]
    if mode == "pressure":
        x = x[:, :, [8, 9, 10, 13, 14]]
    x = np.concatenate([x, np.broadcast_to(state[:, None, :6], (n, 2, 6))], axis=2)
    happened = p["delay"] <= horizon
    target = np.column_stack([happened & ~p["other"], happened & p["other"]])
    prob = np.full((n, 2), np.nan)
    for train, test in groups:
        width = x.shape[2]
        prob[test] = binary(x[train].reshape(-1, width), target[train].ravel(), x[test].reshape(-1, width)).reshape(
            -1, 2
        )
    assert np.isfinite(prob).all()
    prob /= prob.sum(1, keepdims=True).clip(min=1)
    return prob


def angles(p, rank):
    # No future roster selection. Average tied picks rather than preferring a slot.
    live = p["live"][:, 5:]
    chosen = {}
    for key, v in rank.items():
        best = np.where(live, v, -np.inf).max(1)
        top = live & (v == best[:, None])
        chosen[key] = top / top.sum(1, keepdims=True)
    chosen["random"] = live / live.sum(1, keepdims=True)
    return chosen


def audit_ct(d, p, rank, rows, alerts):
    r = p["r"]
    live = p["live"][:, 5:]
    near = p["route"][:, 1, -1, 5:] < p["route"][:, 0, -1, 5:]
    moved = p["shift"]
    away = moved & near
    selected = angles(p, rank)
    wrong = (p["delay"] <= 30) & (p["delay"] > 2) & p["other"]
    for group, mask in dict(
        all=r >= 0,
        opposite=wrong,
        original=(p["delay"] <= 30) & (p["delay"] > 2) & ~p["other"],
        call=alerts,
        success=alerts & wrong,
    ).items():
        if not mask.any():
            continue
        boot = bootstrap(d.series.to_numpy()[r[mask]])
        for key, q in selected.items():
            credit = (moved * q).sum(1)
            ref = selected["random" if key == "last" else "last"]
            gain = credit - (moved * ref).sum(1)
            calm = p["quiet"] & moved
            rows.append(
                dict(
                    metric="CT",
                    scope=group,
                    model=key,
                    ref="random" if key == "last" else "last",
                    n=mask.sum(),
                    players=live[mask].sum(),
                    any_shift=moved[mask].any(1).sum(),
                    shifts=moved[mask].sum(),
                    from_other=away[mask].any(1).sum(),
                    picked=credit[mask].sum(),
                    picked_from_other=(away * q)[mask].sum(),
                    from_rest=calm[mask].any(1).sum(),
                    picked_rest=(calm * q)[mask].sum(),
                    **boot(gain[mask]),
                )
            )


def summarize(d, p, groups, forms, state, rank, t, rows):
    happened, event, direction = fit(state, forms, p, groups, t)
    # Shared event model isolates direction. The pressure and wrong-carrier
    # controls below restrict only site choice, not this shared plant risk.
    pred = {name: np.column_stack([event * (1 - value), event * value]) for name, value in direction.items()}
    for variant in (
        ["pressure", "static", "full"]
        if t == 15
        else ["pressure", "static", "wrong", "earlier", "full", "vacancy", "control"]
    ):
        pred["joint_" + variant] = direct(p, state, groups, t, variant)
    pred["coupled"] = event[:, None] * pred["joint_full"] / pred["joint_full"].sum(1, keepdims=True)
    r, rd = p["r"], p["rd"]
    n = len(load_forecasts()[0])
    won = happened & p["other"]
    actual = np.c_[happened & ~won, won]
    assert np.all(p["shift"] <= p["live"][:, 5:])
    alternatives = dict(
        coupled="move",
        joint_vacancy="joint_full",
        joint_control="joint_vacancy",
        pressure="focus",
        carrier="pressure",
        move="carrier",
        wrong_carrier="carrier",
        wrong_motion="move",
        earlier="move",
        fire="move",
        closest="focus",
        focus="focus",
        joint_pressure="focus",
        joint_static="joint_pressure",
        joint_wrong="joint_full",
        joint_earlier="joint_full",
        joint_full="joint_static",
    )
    for scope, mask in dict(
        all=r >= 0, core=r < n, extra=r >= n, no_nuke=d["map"].to_numpy()[r] != "nuke", split=p["split"]
    ).items():
        compare = bootstrap(d.series.to_numpy()[r[mask]])
        for key, ref in [
            *alternatives.items(),
            ("joint_full", "move"),
            ("joint_full", "focus"),
            ("move", "focus"),
            ("coupled", "focus"),
        ]:
            if scope != "all" and key not in ["joint_full", "move", "coupled"]:
                continue
            if key not in pred:
                continue
            prob = pred[key]

            def err(val, actual=actual):
                return np.square(val - actual).sum(1) + np.square((val - actual).sum(1))

            guess = prob[:, 1] > prob[:, 0]
            refscore = pred[ref]
            if key in ("move", "joint_full", "coupled") and ref == "focus" and happened[mask].any():
                sel = happened & mask
                rows.append(
                    dict(
                        metric="site",
                        scope=scope,
                        seconds=t,
                        model=key,
                        ref=ref,
                        n=sel.sum(),
                        correct_site=(sel & (guess == won)).sum(),
                        **bootstrap(d.series.to_numpy()[r[sel]])((guess[sel] == won[sel]).astype(float) - (~won[sel])),
                    )
                )
            for metric, diff, error in [
                ("three", err(refscore) - err(prob), err(prob)),
                ("other", (refscore[:, 1] - won) ** 2 - (prob[:, 1] - won) ** 2, (prob[:, 1] - won) ** 2),
            ]:
                rows.append(
                    dict(
                        metric=metric,
                        scope=scope,
                        seconds=t,
                        model=key,
                        ref=ref,
                        n=mask.sum(),
                        opposite=won[mask].sum(),
                        plants=happened[mask].sum(),
                        correct_site=(mask & happened & (guess == won)).sum(),
                        recovered=(mask & won & guess).sum(),
                        lost=(mask & happened & ~won & guess).sum(),
                        brier=error[mask].mean(),
                        mean=prob[mask, 1].mean(),
                        **compare(diff[mask]),
                    )
                )
    for key, eligible in dict(
        all=r >= 0,
        vacated=p["gap"].any(1),
        split_vacated=p["split"] & p["gap"].any(1),
        split=p["split"],
        turn=p["turn"],
        split_push=p["split"] & p["toward"],
        clear=p["split"] & (p["margin"] > 0.2),
    ).items():
        for unit, m in [("window", eligible), ("round", choose(p, eligible))]:
            rows.append(
                dict(
                    metric=unit,
                    scope=key,
                    seconds=t,
                    n=m.sum(),
                    rounds=np.unique(rd[m]).size,
                    plants=happened[m].sum(),
                    opposite=won[m].sum(),
                    opposite_rounds=np.unique(rd[m & won]).size,
                    any_shift=(m & won & (p["delay"] > 2) & p["shift"].any(1)).sum(),
                )
            )
    outside = ~p["zone"]
    for key in ["carrier", "move", "joint_pressure", "joint_static", "joint_full", "coupled", "joint_vacancy"]:
        if key not in pred:
            continue
        for threshold in [0.05, 0.1, 0.15, 0.2, 0.3]:
            score = pred[key][:, 1]
            call = choose(p, (score >= threshold) & outside)
            hit = call & won
            if not call.any():
                continue
            ct = hit & (p["delay"] > 2) & p["shift"].any(1)
            rows.append(
                dict(
                    metric="alert",
                    scope="outside",
                    seconds=t,
                    model=key,
                    cut=threshold,
                    n=call.sum(),
                    mean=score[call].mean(),
                    opposite=hit.sum(),
                    focus=(call & happened & ~won).sum(),
                    none=(call & ~happened).sum(),
                    eligible=np.unique(rd[outside & won]).size,
                    lead=np.median(p["delay"][hit]) if hit.any() else np.nan,
                    lead10=(hit & (p["delay"] >= 10)).sum(),
                    any_shift=ct.sum(),
                    turn=(hit & p["turn"]).sum(),
                    split=hit[p["split"]].sum(),
                    vacated=(hit & p["gap"].any(1)).sum(),
                    vacated_calls=(call & p["gap"].any(1)).sum(),
                )
            )
    if t == 30:
        score = pred["joint_full"][:, 1]
        call = choose(p, (score >= 0.2) & outside)
        audit_ct(d, p, rank, rows, call)
        # Same .20 calls, annotated for recent departure. No relaunch after a miss.
        for label, cond in dict(left=p["gap"].any(1), not_left=~p["gap"].any(1)).items():
            m = call & cond
            rows.append(
                dict(
                    metric="departure",
                    scope=label,
                    seconds=t,
                    model="joint_full",
                    n=m.sum(),
                    mean=score[m].mean(),
                    opposite=won[m].sum(),
                    none=(~happened & m).sum(),
                    focus=(happened & ~won & m).sum(),
                    t_win=p["win"][m].sum(),
                    any_shift=(m & won & p["shift"].any(1)).sum(),
                )
            )
        for scope, m in dict(core=r < n, extra=r >= n, no_nuke=d["map"].to_numpy()[r] != "nuke").items():
            hit = m & call & won
            rows.append(
                dict(
                    metric="alert",
                    scope=scope,
                    seconds=t,
                    model="joint_full",
                    cut=0.2,
                    n=(m & call).sum(),
                    mean=score[m & call].mean(),
                    opposite=hit.sum(),
                    none=(m & call & ~happened).sum(),
                    focus=(m & call & happened & ~won).sum(),
                    eligible=np.unique(rd[outside & m & won]).size,
                    lead=np.median(p["delay"][hit]) if hit.any() else np.nan,
                )
            )
        # Estimate precision on held calls by resampling the series represented.
        for key in ("joint_full", "joint_static", "move"):
            v = pred[key][:, 1]
            arrivals = choose(p, (v >= 0.2) & outside)
            ci = bootstrap(d.series.to_numpy()[r[arrivals]])(won[arrivals].astype(float))
            rows.append(
                dict(
                    metric="precision",
                    scope="outside",
                    model=key,
                    seconds=t,
                    cut=0.2,
                    n=arrivals.sum(),
                    opposite=won[arrivals].sum(),
                    mean=v[arrivals].mean(),
                    rate=ci["gain"],
                    low=ci["low"],
                    high=ci["high"],
                )
            )
        # Illustrative local replay pointers only, never used to select a feature.
        hit = call & won & (p["delay"] > 2)
        top = angles(p, rank)["last"]
        for label, mask in [
            ("CT advanced", hit & ((top * p["shift"]).sum(1) == 1)),
            ("no plant", call & ~happened),
            ("focus", call & happened & ~won),
        ]:
            if not mask.any():
                continue
            ix = np.argmax(score * mask)
            ex = d.iloc[r[ix]]
            print(
                label,
                ex.demo,
                "round",
                ex["round"],
                "sec",
                p["sec"][ix],
                "risk",
                round(score[ix], 4),
                "C4 slot",
                p["c"][ix],
                "focus",
                p["focus"][ix],
                "CT",
                np.flatnonzero(top[ix]) + 5,
                "prior CT departure",
                np.where(p["gap"][ix])[0] + 5,
                "plant delay",
                p["delay"][ix],
                flush=True,
            )


def main():
    d, h = development()[:2]
    p = prepare(d, h)
    state, forms, rank = features(d, h, p)
    groups = list(partners(d, p["r"], len(load_forecasts()[0]), "both", True))
    rows = []
    for t in [15, 30]:
        summarize(d, p, groups, forms, state, rank, t, rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "passageswitch.csv", index=False, float_format="%.8f")
    print(
        out.loc[
            (out.scope == "all") & (out.model == "joint_full"),
            ["metric", "seconds", "ref", "n", "opposite", "plants", "correct_site", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Does the pace correction survive smoothing, movement and second losses?

All forecasts use only regular development clock inputs and earlier
out-of-fold estimates. Reconstruct Vale's 29-state attribution and check
its winner adjustment against every held row. Route distance to each
objective yields an access score exp(-distance/850), plus any excess
over the next living teammate. The focus site gets full weight and the
other site half weight. Set that focus at the pause by original carrier
route or T proximity if unheld and retain it throughout. The access
change from one second before the pause and the earlier static bonus
are signed negative for lost T access and positive for lost CT access.
Only excess risk over equally vulnerable living teammates is priced.

The initial pressure model identifies two potential losses, the first
victim and, if dead within five seconds, that shooter. Add the minimum
extra loss implied by each branch. For a same-team repeat, remove one
more victim, recalculating depth after the first deletion. If opponents
reverse and the shooter survives, remove their teammate. If a reversal
also kills the shooter by five seconds, assume no extra loss to avoid
double counting. Use held Vale nontrade second-victim shares per side,
excluding the first victim or surviving shooter, renormalized over legal
alternatives. No exact conditional second-pair distribution is claimed.
The 29-state probabilities and all +15s resolution masses stay fixed.

After examining the pressure results, add Umber's smoke-filtered
projected exposure. For watch, take the maximum over opponents and
24 nearby offsets of ready opposing alignment times a distance penalty
and one plus the candidate player's normalized approach. This is a
spectator geometry proxy. Weight each player's smoothed route term
by this exposure and 0.15 and add to Vale's full raw correction. Each
route term includes a 0.075 current-access bonus if both sides have
at least three living players. Omit both corrections if a carrier is
inside a plant zone without a current C4-selected USE or FIRE proxy.
This describes only the current input. It does not identify a stall.
Watch_all omits this exception. The winner is clipped to the feasible
range allowed by Umber's six-state forecast. Player contributions in
the private factors archive precede clipping and the zone exception.

Watch_actor rotates the smoothed route term among living teammates.
Watch_peer rotates opposing exposure. Watch_prior delays access change
one second, retaining the current static bonus and exposure. Watch_team
gives all living teammates their mean exposure, watch_static keeps only
the static bonus in the new term. Watch_ready ignores the velocity
multiplier on opposing alignment. No actual outcomes enter evaluation
filters. The strength, route, gate and comparisons were selected after
viewing results. Intervals do not correct for this search.

Run --split once per panel then --score, or no arguments for all.
Exploratory development comparisons. Series intervals condition on
forecasts and omit selection among them. No causal interpretation.
"""

import argparse

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from larchearly16 import LINK, WIN, joint
from northearly16 import DEAD, RESP, TEAM
from scipy.special import expit
from tarnearly16 import TO15, compare
from valeflow16 import assignments
from valeflow16 import path as vale

SIGN = np.repeat([-1, 1], 5)


def path(s):
    return OUT / f"wakeflow-{s}-local.npz"


def read(split):
    with np.load(FILE) as f:
        ix = np.flatnonzero(f[split + "_test"].any(0))
        r = f["r"][ix]
        valid = f["valid"][ix]

    def get(file, keys, subset=False):
        with np.load(OUT / f"{file}-local.npz") as f:
            use = ix if subset else slice(None)
            np.testing.assert_array_equal(f["r"][use], r)
            return [f[k][use] for k in keys]

    with np.load(OUT / "radargrid-local.npz") as f:
        grid = f["dist"][r]
        live = f["live"][r]
        lags = f["lags"]
    with np.load(OUT / "pressgrid-local.npz") as f:
        c = f["carrier"][r]
        np.testing.assert_array_equal(live, f["live"][r])
    np.testing.assert_array_equal(live[:, I] & live[:, J], valid)
    names = ["live", "lags", "open", "alt", "dist", "project", "speed"]
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(f["lags"], lags)
        np.testing.assert_array_equal(f["r"][ix], r)
        np.testing.assert_array_equal(f["live"][ix], live)
        route = {k: f[k][ix].astype(float) for k in names[2:]}
    route.update(raw=grid[..., 0].astype(float), direct=grid[..., 1].astype(float))
    with np.load(vale(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        eta = f["priced"]
    (ready,) = get("quaygrid", ["x"], True)
    (ray,) = get("umberline", ["probe"], True)
    cover, stale_cover = get("valeline", ["probe", "lag"], True)
    (prob,) = get(f"tarnearly-{split}", ["branch"])
    arms = ready[:, :5, 3].any(1)
    inside = (c * ready[:, :, 9]).sum(1) > 0
    return dict(
        r=r,
        valid=valid,
        live=live,
        route=route,
        c=c,
        eta=eta,
        arms=arms,
        inside=inside,
        ray=ray,
        cover=cover,
        stale_cover=stale_cover,
        branch=prob,
    )


def second(split, r, valid):
    # Exclude actual trade probability from each assigned return pair.
    # Timing and identities are preintegrated at the original pause.
    def details(name):
        with np.load(OUT / f"{name}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            timed = f["timed"][:, :100].astype(float).reshape(len(r), 50, 2)
            trade = f["returns"].astype(float)
            assert (trade - timed[:, :, 0]).max() < 1e-6
            residual = timed.sum(2) - trade
            assert residual.min() >= -1e-6 and not residual[~valid].any()
            return residual.clip(0)

    current = details(f"valenet-{split}-current")
    drive = details(f"valenet-{split}-drive")
    both = details(f"valerelay-{split}-both")
    probs = (current + drive + both) / 3

    # Sum over the side scoring the kill, then order by victim side.
    def project(p):
        return p.reshape(len(r), 2, 5, 5).sum(2)[:, ::-1]

    return project(probs), project(current), project(drive), project(both)


def masks(g, q, law, equal, uncertainty):
    n = len(q)
    jac = q * uncertainty
    paid = np.zeros((n, 2, 5))
    fatal = np.zeros_like(paid)
    repeat = np.zeros_like(paid)
    reverse = np.zeros_like(paid)
    for k in range(1, 29):
        i = TEAM[k]
        v = 1 - i
        matrix = law[:, k - 1].reshape(n, 5, 5)
        gap = matrix - equal[:, k - 1].reshape(n, 5, 5)
        weight = jac[:, k, None]
        fatal[:, v] += weight * gap.sum(1)
        if DEAD[k]:
            paid[:, i] += weight * gap.sum(2)
        if RESP[k] == 1:
            repeat[:, v] += weight * matrix.sum(1)
        if RESP[k] == 3 and not DEAD[k]:
            reverse[:, i] += weight * matrix.sum(2)
    np.testing.assert_allclose(fatal.sum(2), 0, atol=1e-8)
    np.testing.assert_allclose(paid.sum(2), 0, atol=1e-8)
    assert (repeat[~g["live"].reshape(n, 2, 5)] == 0).all()
    return dict(dead=(paid + fatal).reshape(n, 10), lost=fatal.reshape(n, 10), repeat=repeat, reverse=reverse)


def allocate(g, mass):
    live = g["live"].reshape(len(mass), 2, 5)
    eligible = live[:, :, :, None] & live[:, :, None, :] & ~np.eye(5, dtype=bool)
    flat = eligible / eligible.sum(3, keepdims=True).clip(min=1)
    q = mass[:, :, None, :] * eligible
    prob = q.sum(3, keepdims=True)
    delta = np.where(prob > 1e-12, q / prob.clip(min=1e-12), flat) - flat
    np.testing.assert_allclose(delta.sum(3), 0, atol=1e-8)
    return delta


def access(g, d, scale=850, cut=False, weight=None):
    n = len(d)
    closeness = np.exp(-d / scale) * g["live"][:, None]
    remaining = closeness.reshape(n, 2, 2, 5)
    if cut:
        # k indexes the already removed player. The next removal
        # decreases team depth only above the new replacement.
        remaining = remaining[:, :, :, None, :] * (~np.eye(5, dtype=bool))
    backup = np.partition(remaining, -2, axis=-1)[..., -2:]
    score = remaining + (remaining - backup[..., :1]).clip(0)
    focus = g["focus"] if weight is None else weight
    row = np.arange(n)
    out = score[row, focus] + 0.5 * score[row, 1 - focus]
    return out * np.array([-1, 1])[None, :, None, None] if cut else out.reshape(n, 10) * SIGN


def snapshot(g):
    route = g["route"]
    raw = route["raw"]
    near = np.exp(-raw[:, :, -1] / 850) * g["live"][:, None]
    c = g["c"]
    g["focus"] = np.where(c.any(1), (c[:, None] * near).sum(2).argmax(1), near[:, :, :5].sum(2).argmax(1))
    keep = g["live"].reshape(len(raw), 2, 5).sum(2).min(1) >= 3
    always = keep[:, None] * 0.075

    def delta(key="dist", scale=850, cut=False, weight=None):
        d = route[key]
        u = access(g, d[:, :, -1], scale, cut, weight)
        v = access(g, d[:, :, -3], scale, cut, weight)
        bonus = always[:, :, None, None] if cut else always
        return u - v + bonus * u

    d = route["dist"]
    now = access(g, d[:, :, -1])
    rawscore = access(g, raw[:, :, -1])
    past = access(g, d[:, :, -3])
    half = access(g, d[:, :, -2])
    far = access(g, d[:, :, -5])
    project = access(g, route["project"])
    step = route["speed"][:, :, -2:].sum(2)
    forward = access(g, (d[:, :, -1] - step).clip(0))
    prior = access(g, (d[:, :, -1] + step).clip(0))
    bonus = always * now
    moved = now - past
    peer = np.where(g["live"], rotate(g["live"]), np.arange(10))
    g["peer"] = peer
    ht = (project - now) * 2
    p = dict(
        smooth=moved + bonus,
        plain=moved,
        raw=delta("raw"),
        open=delta("open"),
        straight=delta("direct"),
        alt=delta("alt"),
        wide=delta("dist", 1400),
        close=delta("dist", 450),
        partial=2 * (now - half) + bonus,
        old=past - far + bonus,
        slower=0.5 * (now - far) + bonus,
        ahead=ht + bonus,
        front=forward - now + bonus,
        reverse=prior - now + bonus,
        flip=-moved + bonus,
        fixed=bonus,
        peer=np.take_along_axis(moved, peer, axis=1) + bonus,
        other=delta(weight=1 - g["focus"]),
        pool=(moved + ht) / 2 + bonus,
        literal=moved + always * rawscore,
        clock=moved + always * (now + rawscore) * 0.5,
    )
    return p, {k: delta(k, cut=True) for k in ("raw", "dist")}


def predict(split):
    g = read(split)
    r = g["r"]
    n = len(r)
    q, law, alternative, equal = assignments(split, r, g["valid"])
    base = expit(g["eta"])
    jac = base * (1 - base)
    original = masks(g, q, law, equal, jac)
    fresh = masks(g, q, alternative, equal, jac)
    costs, extra = snapshot(g)
    dead = original["dead"]

    def score(x, mass=dead):
        return (x * mass).sum(1)

    out = {k: score(v) for k, v in costs.items()}
    smooth = costs["smooth"]
    raw = costs["raw"]
    blend = 0.5 * (smooth + raw)
    peer = g["peer"]
    out.update(mix=score(blend), fresh=score(smooth, fresh["dead"]), victim=score(smooth, original["lost"]))
    # Umber measurements compare the actor's present approach with
    # shifted lines of fire. J's aim and readiness point back to I.
    ray = g["ray"]
    risk = ray[:, :, 10].reshape(n, 10, 5).max(2)
    drive = ray[:, :, 16].reshape(n, 10, 5).max(2)
    blind = ray[:, :, 9].reshape(n, 10, 5).max(2)
    v = g["valid"]
    incoming = ray[:, 5 * J + I % 5, 9].reshape(n, 10, 5).max(2)
    assert np.isfinite(drive).all() and v.any(1).all()

    def reassign(block):
        mass = block.reshape(n, 2, 5)
        centered = mass - mass.sum(2, keepdims=True) * g["live"].reshape(n, 2, 5) / g["live"].reshape(n, 2, 5).sum(
            2, keepdims=True
        )
        return centered.reshape(n, 10)

    for k, exposure in dict(angle=risk, drive=drive, own=blind, target=incoming).items():
        term = score(smooth * exposure)
        out["plus_" + k] = out["smooth"] + term
        out["minus_" + k] = out["smooth"] - term
        out["only_" + k] = term
        out["line_" + k] = score(smooth, reassign(exposure) * 0.05)
    # Explore retaining original tempo while adding the smooth
    # access change only where opponents have an aimed shot nearby.
    shift = np.take_along_axis(drive, peer, axis=1)

    def pick(a):
        return a.reshape(n, 10, 5).max(2)

    guard = pick(g["cover"][:, :, 2])
    lag = pick(g["stale_cover"][:, :, 2])
    support = pick(g["cover"][:, :, 11])
    cross = pick(g["cover"][:, :, 4])
    blocked = pick((ray[:, :, 16] - ray[:, :, 10]).clip(0))
    retreat = pick((ray[:, :, 10] - ray[:, :, 16]).clip(0))

    # J's prepared sight can also matter at a nearby shift by J, not I.
    def contact(tag, v):
        out["touch_" + tag] = out["raw"] + score(smooth * v)

    for k, v in dict(
        drive=drive,
        angle=risk,
        move=blocked,
        away=retreat,
        peer=shift,
        guard=guard,
        prior=lag,
        support=support,
        cross=cross,
        side=guard + drive,
        threat=drive * (1 - support),
        balance=guard - support,
        loaded=incoming,
        own=blind,
        t=drive * (SIGN < 0),
        ct=drive * (SIGN > 0),
    ).items():
        contact(k, v)
    out.update(
        touch_raw=out["raw"] + score(raw * drive),
        touch_mix=out["raw"] + score(blend * drive),
        touch_less=out["raw"] + 0.5 * score(smooth * drive),
        touch_more=out["raw"] + 2 * score(smooth * drive),
        touch_front=out["raw"] + score(costs["ahead"] * drive),
        touch_plain=out["raw"] + score(costs["plain"] * drive),
        touch_slow=out["raw"] + score(costs["old"] * drive),
        touch_rotate=out["raw"] + score(costs["peer"] * drive),
        touch_shift=out["raw"] + score(smooth * drive, np.take_along_axis(dead, peer, axis=1)),
        touch_all=out["raw"] + score(smooth, reassign(drive) * 0.05),
        touch_add=out["raw"] + score(smooth * drive) + score(smooth, reassign(drive) * 0.05),
        touch_even=out["raw"] + score(smooth * drive, g["live"] * 0.05),
        touch_joint=out["raw"] + score(smooth * drive, dead + g["live"] * 0.05),
    )
    # Terminal paths estimate how much branch value remains at stake
    # after conditioning on a plant, no plant end or continued play.
    p = g["branch"].astype(float) @ TO15
    closed = p[:, :, 4:6].sum(2)
    plant = p[:, :, 2:4].sum(2)

    def when(ray):
        return score(smooth, masks(g, q, law, equal, ray)["dead"])

    odds = p @ WIN
    out.update(
        guard=when(odds * (1 - odds)),
        early=when(jac * (np.arange(29) <= 14)),
        late=when(jac * (np.arange(29) > 14)),
        pre=when(jac * (1 - plant)),
        planted=when(jac * plant),
        ordinary=when(jac * (1 - closed)),
        ended=when(jac * closed),
        flat=when(np.full_like(jac, 0.15)),
        quiet=when(jac**2 * 5),
    )
    # Second losses. For a repeat the risk-adjusted removal price
    # depends on the identity already removed, for a reversal the
    # excluded player remains alive and depth is unchanged.
    prob, current, momentum, both = second(split, r, g["valid"])

    def tail(share, first_cost, second_cost):
        gap = allocate(g, share)

        def risk(mass, price):
            return (mass[:, :, :, None] * gap * price).sum((1, 2, 3))

        simple = first_cost.reshape(n, 2, 1, 5)
        cascade = risk(original["repeat"], second_cost)
        comeback = risk(original["reverse"], simple)
        separate = risk(original["repeat"], simple)
        return cascade, comeback, separate

    a, b, c = tail(prob, smooth, extra["dist"])
    out.update(
        repeat=out["smooth"] + a,
        answer=out["smooth"] + b,
        both=out["smooth"] + a + b,
        additive=out["smooth"] + c + b,
        light=out["smooth"] + 0.5 * (a + b),
        double=out["smooth"] + 2 * (a + b),
        cascade=a,
        counter=b,
        tail=a + b,
        raw_more=out["raw"] + sum(tail(prob, raw, extra["raw"])[:2]),
        mixed_more=out["mix"] + sum(tail(prob, blend, 0.5 * (extra["dist"] + extra["raw"]))[:2]),
    )
    wrong = np.take_along_axis(prob.reshape(n, 10), peer, axis=1).reshape(n, 2, 5)
    for k, share in dict(curr=current, drive=momentum, both=both, wrong=wrong).items():
        out["second_" + k] = out["smooth"] + sum(tail(share, smooth, extra["dist"])[:2])
    active = g["arms"]
    inside = g["inside"]
    held = g["c"].any(1)
    assert not (active & ~inside).any()
    idle = inside & ~active
    out["touch_tail"] = out["touch_drive"] + a + b
    out["touch_blank"] = out["touch_drive"] * (~idle)
    out["touch_gate"] = out["touch_drive"] * (~inside)
    out["touch_phase"] = out["touch_drive"] * held * (~idle)
    out["touch_held"] = out["touch_drive"] * held
    out["outside"] = out["raw"] * (~inside)
    out["permit"] = out["raw"] * (~idle)
    out["arms_gate"] = out["raw"] * (~active)
    out["stuck"] = out["raw"] * (1 - 2 * idle)
    out["pickup"] = out["raw"] * held
    out["carry"] = out["raw"] * held * (~idle)
    out["ready"] = out["raw"] * (1 + active.astype(float))
    out["odds_drive"] = out["raw"] + when(jac * (1 - plant)) - out["smooth"]
    out["odds_high"] = out["raw"] + out["planted"]
    out["adjust"] = out["raw"] + out["ended"]
    out["gas"] = out["raw"] + out["ordinary"]
    out["tied"] = out["raw"] + out["tail"]
    out["branch"] = out["raw"] + out["guard"] - out["smooth"]
    # 15s plant-state forecast and C4 pickup geometry, no observed plant.
    paid = masks(g, q, law, equal, jac * plant)["dead"]
    heldby = g["c"]
    out["carrier"] = out["raw"] + score(smooth * heldby)
    out["carrier_risk"] = out["raw"] - 0.2 * score(heldby)
    out["carrier_relief"] = out["raw"] + 0.2 * score(heldby)
    out["carrier_early"] = out["raw"] - 0.2 * score(heldby, paid)
    out["carrier_late"] = out["raw"] - 0.2 * score(heldby, dead - paid)
    late = masks(g, q, law, equal, jac * (np.arange(29) > 14))["dead"]
    out["touch_late"] = out["raw"] + score(smooth * drive, late)
    out["touch_fast"] = out["raw"] + score(smooth * drive, dead - late)

    # Retain raw pace as the baseline. Add a structural penalty for
    # site movement into angular exposure separately from victim identity.
    # Under local, each player's coefficient is the same half of the
    # mean branch derivative. No assumption of actual death is required.
    live = g["live"]
    uncertainty = (jac * q).sum(1, keepdims=True)
    local = uncertainty * 0.5 * live
    cvar = uncertainty * live

    def tilted(cost=smooth, angle=drive, weight=local):
        return out["raw"] + score(cost * angle, weight)

    # Reconstitute positive first victim and opener-loss probability
    # at each player. The uniform term is now weighted by side and state.
    lost = np.eye(2)[1 - TEAM[1:]] + np.eye(2)[TEAM[1:]] * DEAD[1:, None]
    mean_loss = (jac[:, 1:] * q[:, 1:]) @ lost
    team = live.reshape(n, 2, 5)
    baseline = (team * (mean_loss / team.sum(2))[:, :, None]).reshape(n, 10)
    total = dead + baseline
    assert total.min() > -1e-8
    out.update(
        local=tilted(),
        local_full=tilted(weight=cvar),
        local_half=tilted(weight=0.5 * local),
        local_joint=tilted(weight=local + dead),
        local_second=tilted() + a + b,
        local_sum=tilted(weight=local + total),
        local_activity=tilted(weight=baseline),
        local_absolute=tilted(weight=total),
        local_actor=tilted(weight=live * 0.1),
        local_strong=tilted(weight=live * 0.15),
        local_even=tilted(weight=live * 0.2),
        local_role=tilted(weight=live * 0.1 + dead),
        local_fresh=tilted(weight=local + fresh["dead"]),
        local_uniform=tilted(angle=live),
        local_center=tilted(weight=reassign(drive) * 0.1, angle=live),
        local_peer=tilted(angle=shift),
        local_old=tilted(costs["old"]),
        local_reverse=tilted(costs["flip"]),
        local_heading=tilted(costs["ahead"]),
        local_entry=tilted(costs["front"]),
        local_swap=tilted(costs["peer"]),
        local_other=tilted(costs["other"]),
        local_raw=tilted(raw),
        local_direct=tilted(costs["straight"]),
        local_open=tilted(costs["open"]),
        local_wide=tilted(costs["wide"]),
        local_short=tilted(costs["close"]),
        local_simple=tilted(costs["plain"]),
        local_fixed=tilted(costs["fixed"]),
        local_static=tilted(angle=risk),
        local_geom=tilted(angle=pick(ray[:, :, 6])),
        local_advance=tilted(angle=blocked),
        local_away=tilted(angle=retreat),
        local_other_side=tilted(angle=incoming),
        local_own=tilted(angle=blind),
        local_ally=tilted(angle=support),
        local_guard=tilted(angle=guard),
        local_both=tilted(angle=drive + guard),
        local_unseen=tilted(angle=drive * (1 - blind)),
        local_alone=tilted(angle=drive * (1 - support)),
        local_t=tilted(angle=drive * (SIGN < 0)),
        local_ct=tilted(angle=drive * (SIGN > 0)),
        local_positive=tilted(angle=drive * (smooth * SIGN > 0)),
        local_negative=tilted(angle=drive * (smooth * SIGN <= 0)),
        local_hold=tilted(angle=drive * held[:, None]),
        local_delay=tilted() * (~idle),
        local_out=tilted() * (~inside),
        local_wait=tilted() * (1 - 2 * idle),
        local_off=tilted(angle=drive * (~idle[:, None])),
        local_supported=tilted(angle=drive * (1 - g["c"].astype(float))),
        local_smooth=tilted() + out["smooth"] - out["raw"],
        joint_old=tilted(costs["old"], weight=dead + live * 0.05),
        joint_peer=tilted(angle=shift, weight=dead + live * 0.05),
        joint_swap=tilted(costs["peer"], weight=dead + live * 0.05),
        joint_blank=out["touch_joint"] * (~idle),
        joint_wait=out["touch_joint"] * (1 - 2 * idle),
        joint_raw=tilted(raw, weight=dead + live * 0.05),
    )

    # Compare a numerically matched 0.15 exposure correction with
    # exactly the same price and the same idle-zone omission across
    # every assignment, timing and role control below. Use no future
    # condition to decide whether to transfer the current correction.
    person = live * 0.15

    def watched(cost=smooth, angle=drive, weight=person):
        return tilted(cost, angle, weight) * (~idle)

    def team_level(field):
        block = field.reshape(n, 2, 5)
        t = team.sum(2)
        mean = block.sum(2) / t
        return np.repeat(mean, 5, axis=1) * live

    team_drive = team_level(drive)

    fast = np.take_along_axis(smooth, peer, axis=1)
    out.update(
        watch=watched(),
        watch_small=watched(weight=0.1 * live),
        watch_large=watched(weight=0.2 * live),
        watch_joint=watched(weight=person + dead),
        watch_all=tilted(weight=person),
        watch_zone=tilted(weight=person) * (~inside),
        watch_negative=tilted(weight=person) * (1 - 2 * idle),
        watch_zero=out["raw"] * (~idle),
        watch_only=watched() - out["raw"] * (~idle),
        watch_ready=watched(angle=risk),
        watch_back=watched(angle=(2 * risk - drive).clip(0)),
        watch_own=watched(angle=blind),
        watch_rays=watched(angle=pick(ray[:, :, 6])),
        watch_peer=watched(angle=shift),
        watch_prior=watched(costs["old"]),
        watch_shift=watched(costs["peer"]),
        watch_actor=watched(fast),
        watch_static=watched(costs["fixed"]),
        watch_motion=watched(costs["plain"]),
        watch_reverse=watched(costs["flip"]),
        watch_arrow=watched(costs["ahead"]),
        watch_route=watched(raw),
        watch_straight=watched(costs["straight"]),
        watch_alt=watched(costs["alt"]),
        watch_near=watched(costs["close"]),
        watch_anchor=watched(costs["other"]),
        watch_team=watched(angle=team_drive),
        watch_center=watched(angle=drive - team_drive),
        watch_share=watched(angle=0.5 * (drive + team_drive)),
        watch_past=watched(0.5 * (smooth + costs["old"])),
        watch_solo=watched(angle=drive * (1 - support)),
        watch_guard=watched(angle=drive + guard),
        watch_clean=watched() + out["smooth"] * (~idle) - out["raw"] * (~idle),
        watch_answer=watched() + (a + b) * (~idle),
    )
    factors = dict(
        lost=raw * dead,
        current=smooth,
        drive=drive,
        threat=person * smooth * drive,
        disabled=idle,
        focus=g["focus"],
    )
    np.testing.assert_allclose((factors["lost"] + factors["threat"]).sum(1) * (~idle), out["watch"], atol=1e-8)
    np.savez(OUT / f"wakeflow-{split}-factors-local.npz", r=r, **factors)

    changed = (np.abs(g["route"]["raw"][:, :, -1] - g["route"]["raw"][:, :, -3]) > 335).any((1, 2))
    out["watch_stable"] = np.where(changed, out["raw"], out["watch"])
    out["watch_clip"] = out["raw"] + (out["watch"] - out["raw"]).clip(-0.01, 0.01)
    out["watch_bound"] = out["watch"].clip(-0.01, 0.01)
    flags = dict(active=active, zone=inside, held=held, jump=changed, exposed=(risk > 0.2).any(1), danger=q[:, 0] < 0.5)
    for k, val in out.items():
        assert val.shape == (n,) and np.isfinite(val).all(), k
    np.savez(path(split), r=r, **out, **{"mask_" + k: v for k, v in flags.items()})
    print("priced", split, flush=True)


def score(d, s, rows):
    with np.load(path(s)) as f:
        r = f["r"]
        changes = {k: f[k] for k in f.files if k != "r" and not k.startswith("mask_")}
        flags = {k[5:]: f[k] for k in f.files if k.startswith("mask_")}
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    for policy in ("clock", "review"):
        with np.load(OUT / f"umberjoint-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            reference = f["blend"]
        with np.load(OUT / f"valeflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            vale = f["pace_safe"]
        flow = reference @ LINK
        prior = reference @ WIN
        low = flow[:, 3]
        high = 1 - flow[:, 2]

        def evaluate(change, prior=prior, low=low, high=high):
            return (prior + change).clip(low, high)

        val = {k: evaluate(v) for k, v in changes.items()}
        np.testing.assert_allclose(val["raw"], vale @ WIN, atol=2e-7)
        val.update(base=prior, vale=vale @ WIN)
        keep = [
            "smooth",
            "raw_more",
            "both",
            "light",
            "mix",
            "mixed_more",
            "ahead",
            "front",
            "pool",
            "wide",
            "fresh",
            "touch_drive",
            "touch_even",
            "touch_joint",
            "local",
            "local_delay",
            "local_joint",
            "local_absolute",
            "joint_blank",
            "watch",
            "watch_large",
            "watch_team",
            "watch_past",
            "watch_all",
            "watch_route",
            "watch_peer",
            "watch_static",
            "watch_share",
            "local_even",
            "watch_clip",
            "watch_near",
            "watch_guard",
        ]
        tests = [("vale", k) for k in val if k not in ("vale", "raw")]
        tests.extend(
            [
                ("touch_" + k, "touch_drive")
                for k in (
                    "angle",
                    "peer",
                    "slow",
                    "rotate",
                    "shift",
                    "own",
                    "side",
                    "tail",
                    "loaded",
                    "front",
                    "raw",
                    "more",
                    "less",
                )
            ]
        )
        tests.extend(
            [
                (k, "touch_joint")
                for k in (
                    "touch_drive",
                    "touch_even",
                    "joint_old",
                    "joint_peer",
                    "joint_swap",
                    "joint_raw",
                    "joint_blank",
                )
            ]
        )
        tests.extend([(k, "local") for k in val if k.startswith("local_")])
        tests.extend([(k, "local") for k in ("touch_joint", "touch_drive", "touch_even")])
        tests.extend([("base", k) for k in ["vale", *keep]])
        tests.extend(
            [
                (k, "smooth")
                for k in (
                    "open",
                    "straight",
                    "alt",
                    "wide",
                    "old",
                    "flip",
                    "partial",
                    "ahead",
                    "front",
                    "peer",
                    "other",
                    "fixed",
                    "pool",
                    "literal",
                    "victim",
                    "fresh",
                    "guard",
                    "flat",
                    "quiet",
                    "clock",
                )
            ]
        )
        tests.extend(
            [
                ("smooth", k)
                for k in (
                    "repeat",
                    "answer",
                    "both",
                    "double",
                    "light",
                    "additive",
                    "plus_angle",
                    "minus_angle",
                    "plus_drive",
                    "minus_drive",
                )
            ]
        )
        tests.extend(
            [
                (k, "both")
                for k in ("answer", "repeat", "second_wrong", "second_curr", "second_drive", "second_both", "additive")
            ]
        )
        tests.extend([(k, "watch") for k in val if k.startswith("watch_")])
        tests.extend([(k, "watch") for k in ("touch_joint", "touch_drive", "joint_blank", "local_delay")])
        losses = {k: dict(win=(y - v) ** 2) for k, v in val.items()}
        compare(rows, s, policy, "all", frame, losses, tests, r >= 0)
        away = flags["held"] & ~flags["zone"]
        masks = dict(
            holding=away,
            dropped=~flags["held"],
            zone=flags["zone"],
            arming=flags["active"],
            idle_zone=flags["zone"] & ~flags["active"],
            jump=flags["jump"],
            stable=~flags["jump"],
            danger=flags["danger"],
            exposed=flags["exposed"],
            quiet=~flags["exposed"],
        )
        for tag, mask in masks.items():
            if mask.sum() < 20:
                continue
            tests = [
                ("vale", k)
                for k in (
                    "smooth",
                    "both",
                    "ahead",
                    "pool",
                    "raw_more",
                    "mix",
                    "wide",
                    "touch_drive",
                    "touch_tail",
                    "permit",
                    "stuck",
                    "touch_joint",
                    "local",
                    "local_delay",
                    "local_joint",
                    "watch",
                    "watch_all",
                    "watch_team",
                    "watch_share",
                )
            ]
            tests.extend(
                [
                    ("smooth", "both"),
                    ("second_wrong", "both"),
                    ("peer", "smooth"),
                    ("old", "smooth"),
                    ("base", "smooth"),
                    ("base", "vale"),
                    ("base", "watch"),
                    ("watch_peer", "watch"),
                    ("watch_prior", "watch"),
                ]
            )
            compare(rows, s, policy, tag, frame, losses, tests, mask)
        conditional = reference[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
        full = {k: joint(flow, conditional, val[k]) for k in keep}
        np.savez(OUT / f"wakeflow-{s}-{policy}-local.npz", r=r, **full)
    print("scored", s, flush=True)


def report():
    d = development()[0]
    rows = []
    for s in SPLITS:
        score(d, s, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "wakeflow.csv", index=False, float_format="%.10f")
    x = df.query(
        "split=='strict' and policy=='review' and scope=='all' and ref=='vale' "
        "and model in ['smooth','both','watch','watch_all','watch_clip']"
    )
    print(x[["model", "base", "score", "series_low", "gain", "series_high"]].round(7).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split:
        predict(args.split)
        return
    if not args.score:
        for s in SPLITS:
            predict(s)
    report()


if __name__ == "__main__":
    main()

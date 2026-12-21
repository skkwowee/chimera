"""Juniper. Does early gun damage reveal how to adjust later round odds?

Compare frozen spectator forecasts on all preplant development clocks.
Each demo starts empty. Never use current-round outcomes for adjustment.
Prior windows start at 10, 15, 20 and 25 seconds when present. Hit is
the unique first opposing firearm damage link within the next 192 ticks.
A tied link or no qualifying event has zero target for every link. Score
T shooter as +1 and CT shooter as -1. Subtract the expected signed result
using the same outer-held Shoal Team forecasts for all 50 directed links.
Kill controls use the analogous firearm death within 320 ticks. These
sampled exchanges need not be the first contact of a round.

Opening adds to Lindenblend Narrow 0.4 times summed early hit residuals
over all earlier rounds divided by 20 plus total predicted unique hit
mass over ALL earlier preplant windows. Pulse_busy restricts both label
and expected mass in the numerator to links where either endpoint had
a potential step cue at that earlier forecast. Multiply the sum by 0.8
and divide by 20 plus current round number. Clip all adjustments to the
existing feasible limits. Pulse_any keeps all links at this weight.
Pulse_together keeps all links if any player has a cue. Shift rotates
among living teammates. Stale moves the cue one second earlier. Club
reverses the sign after switching sides. Skip drops the previous round.
Freeze uses only prior rounds through round 12. Robust_cover averages
Pulse_busy and Pulse_together offsets. The stream audit independently
reproduces Opening and Pulse_busy after each completed round.

Oak provides a one-second flag for an anonymous in-radius step-tagged
player_sound in a 125ms bin without a friendly match. Missing is zero.
This cannot establish hearing or which opponent caused a reaction.
Cue_turn and Cue_advance use another diagnostic with the latest step
from the specific rival 32-63 ticks earlier, in range at the immediately
preceding 8Hz pose. Require at least ten degrees toward or over 40 units
along that bearing over four subsequent pose intervals ending by cutoff.
Cue_before and Cue_wrong use preceding or teammate motion respectively.
No claims of intent or causal effect. No held forecast enters a fit.

Separately test recurrence on future gun damage at the current clock.
Tilt held link probabilities exponentially while preserving total hit
mass. For Pulse use twice the raw Pulse_busy offset positive on T and
negative on CT attacks, for Opening its raw offset divided by .4. Same
uses prior same-side shooter residual over three plus expected exposure.
Club follows players through halftime. Rotate uses another live slot.
Pair averages shooter and target corrections. Link sums pairwise Brier
over 50 links. Direction scores T landing the first hit, Given scores
T conditional on an observed unique hit as a retrospective diagnostic.

Gain is reduced Brier. Clock weights observations equally. Review balances
series, rounds and pauses. ECE uses ten bins. At_risk compares earliest
available clocks with equal weight by round number after halftime.
Standardized restores the initial halftime absolute lead distribution
(0-2, 4, 6+) for each round retaining all supported strata. This cannot
recover unobserved rounds. Front is rounds 13-18 and Back 19-24.
R1-12 and R1-14 retain all demos. Four overlapping refits. Series
intervals omit fitting, weighting and selection uncertainty from over
400 exploratory contrasts. Neither independent reserve was accessed.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from larchearly16 import LINK
from lindenstart16 import sample, setup
from order16 import weights
from reefgrid16 import read as roster
from tarnearly16 import compare
from zephyrflow16 import calibrate

I = np.repeat(np.arange(10), 5)
J = np.tile(np.arange(5), 10) + 5 * (I < 5)
SIGN = np.where(I < 5, 1.0, -1.0)


def source(z, s):
    tr, te = z["flags"][s]
    assert not (tr & te).any()
    ix = te.any(0)
    g = setup(z, ix)
    r = g["r"]
    f = g["frame"]
    g["peer"] = z["peer"][ix]
    g["ids"] = z["ids"][ix]
    with np.load(OUT / "islegrid-local.npz") as h:
        np.testing.assert_array_equal(r, h["r"][ix])
        pos = h["pos"][ix]
        delay = h["delay"][ix]
    fold = te[:, ix].argmax(0)
    for a in f.groupby(["series", "demo"]).indices.values():
        assert np.unique(fold[a]).size == 1
    with np.load(OUT / "oakgrid-local.npz") as h:
        g["step"] = h["action"][ix, :, :2].any(2)
        g["stale"] = h["stale"][ix, :, :2].any(2)
    g["fired"] = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:].sum(1) > 0
    g["route"] = z["route"][ix][np.arange(len(r)), z["focus"][ix], -1]
    g["equip"] = g["gear"] * g["live"]
    gear = g["equip"].reshape(len(r), 2, 5).sum(2)
    size = g["live"].reshape(len(r), 2, 5).sum(2)
    g["buy"] = np.repeat(gear / size.clip(1) < 3000, 5, axis=1)
    g["full"] = size.sum(1) == 10
    p, h = load(f"shoalnet-{s}-team", r, "p260", "hit260")
    g["wake"] = load(f"wakesite-{s}-readout", r, "fate")[0][:, :, 0].astype(float)
    for k, name, q in ((0, "kill", p), (1, "hit", h)):
        y = np.zeros((len(r), 2, 50))
        a = np.flatnonzero(pos[:, k] < 50)
        y[a, (delay[a, k] >= 64).astype(int), pos[a, k]] = 1
        assert np.all(delay[a, k] <= (320 if k == 0 else 192))
        q = q.astype(float).reshape(len(r), 2, -1, 50).sum(2)
        assert np.all(q.sum((1, 2)) < 1.0001)
        g[name] = dict(y=y, p=q)
    return g


def collapse(g, values):
    j = g["idx"]
    u = np.zeros((len(g["first"]), *values.shape[1:]))
    np.add.at(u, j, values)
    return u


def context(g):
    out = {}
    j = g["idx"]
    r = g["rd"][g["first"]]
    pa, pb = np.where(g["past"])
    age = r[pa] - r[pb]
    same = g["orient"][pa, pb]
    tags = dict(
        side=1,
        club=same,
        same=(same > 0),
        skip=age >= 2,
        decay=2 ** (-(age - 1) / 3),
        old=age >= 4,
        recent=age < 4,
        reset=(r[pa] <= 12) == (r[pb] <= 12),
    )
    live = g["live"]
    weak = g["buy"]

    def total(v, mode):
        return np.bincount(pa, v[pb] * tags[mode], minlength=len(r))

    for name in ("kill", "hit"):
        z = g[name]
        err = z["y"] - z["p"]
        p = z["p"].sum(1)
        opp = p.sum(1)
        obs = z["y"].sum((1, 2))
        cum = collapse(g, np.column_stack([opp, obs]))
        fast = z["p"][:, 0].sum(1)
        fr = g["full"][:, None]
        step = g["step"] & live
        gun = g["fired"] & live
        quiet = ~gun.any(1)
        base = err.sum(1)
        t = p[:, :25].sum(1)
        direction = t / opp.clip(1e-10)
        timing = fast / opp.clip(1e-10)
        candidates = dict(
            margin=base @ SIGN,
            total=obs - opp,
            early=err[:, 0] @ SIGN,
            late=err[:, 1] @ SIGN,
            conditional=base[:, :25].sum(1) - (obs - opp) * direction,
            speed=err[:, 0].sum(1) - (obs - opp) * timing,
            active=(obs - opp) * (2 * direction - 1),
            fast=err[:, 0].sum(1),
            slow=err[:, 1].sum(1),
            terror=base[:, :25].sum(1),
            defense=-base[:, 25:].sum(1),
        )
        for k, w in dict(
            low=weak[:, I],
            exposed=weak[:, J],
            cheap=weak[:, I] | weak[:, J],
            rich=~(weak[:, I] | weak[:, J]),
            mirror=weak[:, I] & weak[:, J],
            full=fr,
            short=~fr,
            actor=gun[:, I],
            target=gun[:, J],
            step=step[:, I],
            heard=step[:, J],
            silent=quiet[:, None],
            early_round=g["clock"][:, None] <= 25,
            late_round=g["clock"][:, None] > 25,
            disadvantaged=g["gear"][:, I] < g["gear"][:, J],
            own=g["gear"][:, I] < 3000,
            other=g["gear"][:, J] < 3000,
        ).items():
            candidates[k] = (base * w) @ SIGN
            candidates[k + "_tempo"] = (base * w).sum(1)
        for k, v in candidates.items():
            u = collapse(g, v)
            for mode in (
                ("side", "club", "decay", "skip", "same")
                if k in ("total", "margin", "speed", "conditional", "low", "exposed", "cheap", "early", "late")
                else ["side"]
            ):
                rate = total(u, mode) / (20 + total(cum[:, 0], "side" if mode == "club" else mode))
                out[f"{name}_{k}_{mode}"] = 0.10 * rate[j]
    return out


def evaluate(g, s, policy, offset):
    r = g["r"]
    narrow = load(f"lindenblend-{s}-{policy}", r, "narrow")[0]
    bound = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
    bank = {k: (narrow + d).clip(bound[:, 3], 1 - bound[:, 2]) for k, d in offset.items()}
    bank["narrow"] = narrow
    return bank


def pressure(g):
    inv = g["idx"]
    first = g["first"]
    rr = g["rd"][first]
    ii, jj = np.where(g["past"])
    same = g["orient"][ii, jj]
    age = rr[ii] - rr[jj]
    out = {}

    def cumsum(v, w=1):
        return np.bincount(ii, v[jj] * w, minlength=len(rr))

    early = g["clock"] <= 25
    current = abs(g["starting"]) < 0.2
    guns = g["fired"].any(1)
    cue = g["step"]
    peer = g["peer"]
    other = cue[np.arange(len(inv))[:, None], peer]
    for key in ("hit", "kill"):
        y = g[key]["y"].sum(1)
        q = g[key]["p"].sum(1)
        d = y - q
        observed = y.sum(1)
        exposure = q.sum(1)
        signed = d @ SIGN
        frac = (q @ SIGN) / exposure.clip(0.00001)
        direction = (y @ SIGN) - frac * observed
        incidence = (observed - exposure) * frac
        total = collapse(g, exposure)
        den = 20 + cumsum(total)
        base = collapse(g, signed * early)

        def types(k, w=1, base=base, total=total, key=key):
            out[key + "_" + k] = (0.1 * cumsum(base, w) / (20 + cumsum(total, np.abs(w))))[inv]

        for k, t in dict(
            cross=same,
            once=age == 1,
            side=same > 0,
            skip=age > 1,
            reset=(rr[ii] <= 12) == (rr[jj] <= 12),
            fade=2 ** (-(age - 1) / 4),
            hold=rr[jj] <= 12,
            fast=age <= 3,
        ).items():
            types(k, t)

        def add(k, x, den=den, key=key):
            out[key + "_" + k] = (0.1 * cumsum(collapse(g, x)) / den)[inv]

        for k, v in dict(
            before=early,
            short=g["clock"] <= 20,
            middle=(g["clock"] > 25) & (g["clock"] <= 45),
            end=g["clock"] > 45,
            long=g["clock"] <= 30,
            opening=g["clock"] <= 15,
            initial=g["clock"] == 10,
            first=early & g["full"],
            front=early & ~g["full"],
            silent=early & ~guns,
            shoot=early & guns,
            even=early & current[inv],
            uneven=early & ~current[inv],
            weak=early & g["buy"].any(1),
            strong=early & ~g["buy"].any(1),
            very=early & (exposure > 0.3),
            thin=early & (exposure <= 0.3),
            heard=early & cue.any(1),
            quiet=early & ~cue.any(1),
        ).items():
            add(k, signed * v)
        for k, v in dict(
            raw=y @ SIGN,
            forecast=q @ SIGN,
            incidence=incidence,
            duel=direction,
            mass=observed - exposure,
            turn=(g[key]["y"][:, 0] - g[key]["p"][:, 0]) @ SIGN,
            delayed=(g[key]["y"][:, 1] - g[key]["p"][:, 1]) @ SIGN,
            actor=(d * cue[:, I]) @ SIGN,
            wrong=(d * other[:, I]) @ SIGN,
            victim=(d * cue[:, J]) @ SIGN,
            foes=(d * cue[:, I] * cue[:, J]) @ SIGN,
            noalert=(d * ~cue[:, I]) @ SIGN,
            t=d[:, :25].sum(1),
            ct=-d[:, 25:].sum(1),
        ).items():
            add(k, v * early)
        for k, x in dict(
            early=base,
            tempo=collapse(g, exposure - observed),
            heat=collapse(g, exposure),
            later=collapse(g, -signed * (~early)),
        ).items():
            for tag, y0 in dict(
                half=0.5,
                normal=1,
                twice=2,
                thrice=3,
                more=4,
                low=current,
                high=~current,
                slower=1 / (1 + 0.05 * rr),
                opposite=-1,
            ).items():
                out[key + "_" + k + "_" + tag] = (0.1 * cumsum(x) / den * y0)[inv]
        small = collapse(g, exposure * early)
        out[key + "_adjust"] = (0.1 * cumsum(base) / (10 + cumsum(small)))[inv]
        out[key + "_per"] = (0.1 * cumsum(base) / (10 + rr))[inv]
        out[key + "_zero"] = (0.1 * cumsum(base) / (20 + rr))[inv]
        out[key + "_dampen"] = out[key + "_adjust"] * ~g["critical"]
    return out


def auditory(g):
    ix = np.flatnonzero(g["clock"] <= 25)
    r = g["r"][ix]
    n = len(ix)
    live = g["live"][ix]
    peer = g["peer"][ix]
    turn, approach, prior, prior_move, wrong, wrong_move = [np.zeros((n, 50), bool) for _ in range(6)]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    with np.load(OUT / "demosound-local.npz") as f:
        step = f["events"][r, -2:, :, 1]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -3:][:, :, I, J].any(1)
    with np.load(OUT / "fireclock-local.npz") as f:
        guns = f["counts"][r, -2:].sum(1) > 0
    close = np.linalg.norm(pose[:, -1, I, :3] - pose[:, -1, J, :3], axis=2)
    active = live[:, I] & live[:, J]

    def test(m):
        present = (step[:, m, J, 0] > 0) & active
        a, b = np.where(present)
        i = I[b]
        j = J[b]
        msg = step[a, m, j]
        tick = 15 - msg[:, 1].astype(int) // 8 - (1 - m) * 4
        pos = pose[a, tick, i, :3]
        prox = np.linalg.norm(msg[:, 3:6] - pos, axis=1) <= msg[:, 2]
        valid = np.zeros_like(present)
        valid[a, b] = prox
        if m == 0:
            bearing = msg[:, :2] - pos[:, :2]
            az = np.rad2deg(np.arctan2(bearing[:, 1], bearing[:, 0]))
            assert tick.min() >= 8 and tick.max() <= 11
            for u, v, w, t in (
                (turn, approach, i, tick),
                (prior, prior_move, i, tick - 4),
                (wrong, wrong_move, peer[a, i], tick),
            ):
                before = pose[a, t, w]
                after = pose[a, t + 4, w]
                u[a, b] = prox & (
                    (abs((before[:, 3] - az + 180) % 360 - 180) - abs((after[:, 3] - az + 180) % 360 - 180)) >= 10
                )
                v[a, b] = prox & (
                    ((after[:, :2] - before[:, :2]) * bearing).sum(1)
                    > 40 * np.maximum(np.linalg.norm(bearing, axis=1), 1)
                )
        return valid

    prev = test(0)
    step0 = test(1)
    step_any = prev | step0
    cue = g["step"][ix]
    area = cue[:, I]
    gun = guns[:, J] & (close < 2000)
    direction = g["hit"]["p"][ix].sum(1)
    pulse = g["hit"]["y"][ix].sum(1)
    v = (pulse - direction) * SIGN
    sign = np.arange(10) < 5

    def team(a):
        return np.repeat(a.reshape(n, 2, 5).sum(2), 5, 1)

    def toggle(a):
        return a[np.arange(n)[:, None], peer][:, I]

    pair = step_any[np.arange(n)[:, None], 5 * I + peer[:, J] % 5]
    groups = dict(
        in_range=step_any,
        source_shift=pair,
        emitted=step[:, :, J, 0].sum(1) > 0,
        old=prev,
        new=step0,
        sound=step_any | gun,
        gun=gun,
        target_step=area & step_any,
        third=area & ~step_any,
        missed=step_any & ~area,
        unseen=step_any & ~seen,
        hidden=area & ~seen,
        visible=area & seen,
        no_gun=area & ~gun,
        fire=area & gun,
        stale=g["stale"][ix][:, I],
        both=area & cue[:, J],
        alone=area & ~cue[:, J],
        one=area & (team(cue)[:, I] == 1),
        many=area & (team(cue)[:, I] > 1),
        rotated=toggle(cue),
        any=team(cue)[:, I] > 0,
        side_t=area & sign[I],
        side_ct=area & ~sign[I],
        turn=turn,
        before=prior,
        wrong=wrong,
        advance=approach,
        retreat=prev & ~approach,
        early_move=prior_move,
        wrong_move=wrong_move,
    )
    inv = g["idx"]
    a, b = np.where(g["past"])
    den = 20 + np.bincount(a, collapse(g, g["hit"]["p"].sum((1, 2)))[b])
    result = {}
    for key, mask in groups.items():
        u = np.bincount(inv[ix], (v * mask).sum(1), minlength=len(den))
        result["cue_" + key] = (0.4 * np.bincount(a, u[b]) / den)[inv]
    return result


def personal(g, offset):
    h = g["hit"]
    p = h["p"].sum(1)
    y = h["y"].sum(1)
    inv = g["idx"]
    first = g["first"]
    rr = g["rd"][first]
    i, j = np.where(g["past"])
    same = g["orient"][i, j] > 0
    shooter = np.eye(10)[I]
    victim = np.eye(10)[J]
    early = g["clock"] <= 25
    wide = g["clock"] <= 40

    def running(v, mask=1.0):
        return np.column_stack([np.bincount(i, v[j, k] * mask, minlength=len(rr)) for k in range(v.shape[1])])

    def updates(flag):
        past = collapse(g, (y - p) * flag[:, None])
        q = collapse(g, p * flag[:, None])
        return past, q

    excess, base = updates(early)
    slot = g["ids"][first]
    assert np.array_equal(g["ids"], slot[inv])

    def roles(exposure, inc, feature):
        power = exposure @ feature
        advance = inc @ feature
        correct = running(advance, same) / (3 + running(power, same))
        raw = running(advance) / (3 + running(power))

        # Reindex by anonymous club role before pooling pre/post swap.
        def to_club(x):
            club = np.take_along_axis(x, slot.argsort(1), axis=1)
            return np.take_along_axis(running(club), slot, axis=1)

        club = to_club(advance) / (3 + to_club(power))
        t = {}
        for k, x in dict(same=correct, club=club, raw=raw).items():
            t[k] = x[inv]
        t["rotate"] = correct[inv[:, None], g["peer"]]
        t["team"] = np.repeat(correct.reshape(-1, 2, 5).mean(2), 5, 1)[inv]
        t["individual"] = t["same"] - t["team"]
        return t

    attackers = roles(base, excess, shooter)
    defenders = roles(base, excess, victim)
    delta = {}
    live = g["live"]
    sign = g["sign"]
    area = np.exp(-g["route"] / 850) * live
    weights = dict(
        live=live, home=area, gear=g["equip"] / 5000, action=p @ shooter * 5, threat=p @ victim * 5, step=g["step"]
    )

    def margin(w):
        return (w * sign).sum(1)

    for k, x in attackers.items():
        for tag, weight in weights.items():
            delta[k + "_" + tag] = 0.02 * margin(x * weight)
            delta[k + "_pair_" + tag] = 0.012 * margin((x - defenders[k]) * weight)
    rate = running(excess @ SIGN[:, None]) / (20 + running(collapse(g, p.sum(1, keepdims=True))))
    a = rate[inv]
    shifts = dict(
        opening=a * SIGN,
        wide=running(updates(wide)[0] @ SIGN[:, None])[inv]
        / (20 + running(collapse(g, p.sum(1, keepdims=True)))[inv])
        * SIGN,
    )
    for k, x in attackers.items():
        shifts[k] = x[:, I]
        shifts["pair_" + k] = 0.5 * (x[:, I] + defenders[k][:, J])
    np.testing.assert_allclose(a[:, 0] * 0.4, offset["opening"])
    shifts["pulse"] = 2 * offset["pulse_busy"][:, None] * SIGN
    shifts["pulse_negative"] = -shifts["pulse"]
    shifts["both"] = shifts["opening"] + 0.5 * shifts["individual"]
    shifts["negative"] = -shifts["opening"]
    shifts["extra"] = 2 * shifts["opening"]
    shifts["large"] = 4 * shifts["opening"]
    losses = {}
    mass = p.sum(1, keepdims=True)
    t = y[:, :25].sum(1)

    def measure(key, v):
        assert np.isfinite(v).all()
        tp = v[:, :25].sum(1)
        losses[key] = dict(
            link=np.square(y - v).sum(1), direction=(t - tp) ** 2, given=(t - tp / mass[:, 0].clip(1e-10)) ** 2
        )

    measure("held", p)
    for key, tilt in shifts.items():
        scaled = p * np.exp(tilt)
        v = scaled * (mass / scaled.sum(1, keepdims=True).clip(min=1e-12))
        measure(key, v)
        delta["post_" + key] = 0.20 * (v[:, :25].sum(1) - p[:, :25].sum(1))
    return delta, losses


def variants(g):
    p = g["hit"]["p"].sum(1)
    y = g["hit"]["y"].sum(1)
    valid = g["clock"] <= 25
    v = (y - p) * SIGN * valid[:, None]
    rr = g["rd"][g["first"]]
    inv = g["idx"]
    i, j = np.where(g["past"])
    peer = g["peer"]
    cue = g["step"]
    other = cue[np.arange(len(inv))[:, None], peer]
    stale = g["stale"]
    hearing = np.repeat(cue.reshape(len(inv), 2, 5).sum(2), 5, 1)
    channels = dict(
        any=1,
        busy=cue[:, I] | cue[:, J],
        duo=cue[:, I] & cue[:, J],
        quiet=~(cue[:, I] | cue[:, J]),
        attacker=cue[:, I],
        victim=cue[:, J],
        victim_shift=other[:, J],
        actor_shift=other[:, I],
        victim_ago=stale[:, J],
        actor_ago=stale[:, I],
        alone=cue[:, J] & ~cue[:, I],
        many=hearing[:, I] >= 2,
        multi=hearing[:, J] >= 2,
        strong=~g["buy"][:, I],
        weak=g["buy"][:, I],
        oppose=g["buy"][:, J],
        free=~g["buy"][:, J],
        balanced=abs(g["current"][:, None]) < 0.2,
        mismatch=abs(g["current"][:, None]) >= 0.2,
        actor_gun=g["fired"][:, I],
        victim_gun=g["fired"][:, J],
        shift=other[:, I] | other[:, J],
        stale=stale[:, I] | stale[:, J],
        together=(hearing[:, I] + hearing[:, J]) > 0,
        fired=g["fired"][:, I] | g["fired"][:, J],
        t_busy=(I < 5) & (cue[:, I] | cue[:, J]),
        ct_busy=(I >= 5) & (cue[:, I] | cue[:, J]),
        t=I < 5,
        ct=I >= 5,
        ct_victim=(I < 5) & cue[:, J],
        t_victim=(I >= 5) & cue[:, J],
    )
    scores = {}
    for name, w in channels.items():
        u = collapse(g, (v * w).sum(1))
        raw = np.bincount(i, u[j], minlength=len(rr))
        scores[name] = (0.4 * raw / (20 + rr))[inv]
    mask = cue[:, I] | cue[:, J]
    for name, t in dict(
        tap=g["clock"] <= 20,
        prolong=g["clock"] <= 30,
        late=g["clock"] > 25,
        first=g["clock"] == 10,
        opening=g["full"] & valid,
    ).items():
        u = collapse(g, ((y - p) * mask * t[:, None]) @ SIGN)
        scores[name] = (0.4 * np.bincount(i, u[j], minlength=len(rr)) / (20 + rr))[inv]
    u = collapse(g, (v * mask).sum(1))
    for name, t in dict(
        skip=rr[i] - rr[j] > 1,
        same=g["orient"][i, j] > 0,
        club=g["orient"][i, j],
        freeze=rr[j] <= 12,
        decay=2 ** (-(rr[i] - rr[j] - 1) / 4),
    ).items():
        scores[name] = (0.4 * np.bincount(i, u[j] * t, minlength=len(rr)) / (20 + rr))[inv]
    return scores


def audit(g, delta):
    # Independent streaming check: advance only once all forecasts from the current round exist.
    p = g["hit"]["p"].sum(1)
    y = g["hit"]["y"].sum(1)
    cue = g["step"]
    for ix in g["frame"].groupby(["series", "demo"]).indices.values():
        count = 0.0
        den = 20.0
        total = 0.0
        for rd in np.unique(g["rd"][ix]):
            a = ix[g["rd"][ix] == rd]
            assert np.max(abs(delta["pulse_busy"][a] - 0.8 * total / (20 + rd))) < 1e-10
            assert np.max(abs(delta["opening"][a] - 0.4 * count / den)) < 1e-10
            den += p[a].sum()
            b = a[g["clock"][a] <= 25]
            diff = y[b] - p[b]
            active = cue[b][:, I] | cue[b][:, J]
            count += diff[:, :25].sum() - diff[:, 25:].sum()
            total += (diff * active)[:, :25].sum() - (diff * active)[:, 25:].sum()


def compare_contacts(g, s, losses, rows):
    frame = g["frame"]
    actual = g["hit"]["y"].sum((1, 2)) > 0
    for label, mask in dict(all=g["rd"] > 0, early=g["clock"] <= 25, prefix=g["rd"] <= 12).items():
        if s != "strict" and label != "all":
            continue
        for key in ("link", "direction", "given"):
            use = mask & actual if key == "given" else mask
            bank = {k: {key: v[key]} for k, v in losses.items()}
            tests = [
                ("held", k)
                for k in (
                    "opening",
                    "negative",
                    "pulse",
                    "pulse_negative",
                    "same",
                    "rotate",
                    "individual",
                    "pair_same",
                    "pair_team",
                    "club",
                )
            ]
            results = []
            compare(results, s, "clock", label, frame, bank, tests, use)
            for a in results:
                rows.append(
                    dict(
                        split=s,
                        policy="clock",
                        scope=label,
                        n=a["n"],
                        series=a["series_n"],
                        task=key,
                        ref=a["ref"],
                        model=a["model"],
                        base=a["base"],
                        score=a["score"],
                        gain=a["gain"],
                        low=a["series_low"],
                        high=a["series_high"],
                        omit=a["series_omit_min"],
                        up=a["series_up"],
                    )
                )


def timing(g, s, bank, rows):
    from tidetail16 import intervals

    first = g["first"]
    rd = g["rd"][first]
    demo = g["code"]
    halftime = g["lead"][first][rd == 13]
    assert len(halftime) == demo.max() + 1
    gap = np.digitize(abs(halftime), [3, 5])
    shares = np.bincount(gap, minlength=3) / len(gap)
    raw = np.zeros(len(rd))
    std = np.zeros_like(raw)
    for k in range(13, 25):
        ix = np.flatnonzero(rd == k)
        strata = gap[demo[ix]]
        available = np.bincount(strata, minlength=3)
        if ((available == 0) & (shares > 0)).any():
            continue
        raw[ix] = 1 / len(ix)
        std[ix] = shares[strata] / available[strata]
    keys = [
        ("narrow", "pulse_busy"),
        ("opening", "pulse_busy"),
        ("pulse_club", "pulse_busy"),
        ("pulse_together", "pulse_busy"),
        ("pulse_shift", "pulse_busy"),
        ("pulse_stale", "pulse_busy"),
    ]
    for policy, v in dict(at_risk=raw, standardized=std).items():
        for name, eligible in dict(half=rd >= 13, front=rd <= 18, back=rd > 18).items():
            keep = (v > 0) & eligible
            a = first[keep]
            f = g["frame"].iloc[a]
            if f.series.nunique() < 2:
                continue
            w = v[keep] / v[keep].sum()
            loss = {k: (bank[k][a] - g["y"][a]) ** 2 for k in set(t for pair in keys for t in pair)}
            diff = np.column_stack([loss[r] - loss[m] for r, m in keys])
            ci = intervals(f, w, diff)
            for i, (ref, m) in enumerate(keys):
                rows.append(
                    dict(
                        split=s,
                        policy=policy,
                        scope=name,
                        n=len(a),
                        series=f.series.nunique(),
                        ref=ref,
                        model=m,
                        base=w @ loss[ref],
                        score=w @ loss[m],
                        gain=w @ diff[:, i],
                        low=ci["series_low"][i],
                        high=ci["series_high"][i],
                        up=ci["series_up"][i],
                        omit=ci["series_omit_min"][i],
                        demos=len(np.unique(demo[keep])),
                        rounds=len(a),
                        round_numbers=len(np.unique(rd[keep])),
                    )
                )


def coverage(g, s, rows):
    cue = g["step"]
    y = g["hit"]["y"].sum(1)
    p = g["hit"]["p"].sum(1)
    actor = cue[:, I]
    other = cue[:, J]
    old = g["stale"][:, I] | g["stale"][:, J]
    for key, w in dict(
        any=np.ones_like(y),
        pulse=actor | other,
        both=actor & other,
        off=~(actor | other),
        old=old,
        actor=actor,
        recipient=other,
        team=cue.any(1)[:, None],
    ).items():
        valid = g["clock"] <= 25
        yes = (y * w)[valid]
        est = (p * w)[valid]
        rows.append(
            dict(
                split=s,
                policy="clock",
                task="support",
                scope="early",
                model=key,
                n=valid.sum(),
                events=round(yes.sum()),
                t_hits=round(yes[:, :25].sum()),
                ct_hits=round(yes[:, 25:].sum()),
                expected=est.sum(),
                expected_t=est[:, :25].sum(),
            )
        )


def robust(g, b):
    u = b["pulse_busy"]
    q = b["pulse_together"]
    rd = g["rd"]
    balance = abs(g["starting"])[g["idx"]] < 0.2
    score = np.where(rd <= 24, 12, 15 + 3 * ((rd - 25) // 6)) - (rd - 1 + abs(g["lead"])) / 2
    out = dict(
        low=0.75 * u,
        high=1.25 * u,
        half=0.5 * u,
        point=u * ~g["critical"],
        cool=u * np.clip(score / 3, 0, 1),
        cover=0.5 * (u + q),
        scene=0.5 * (u + b["pulse_many"]),
        blend=0.5 * (u + b["opening"]),
        club_mix=0.5 * (u + b["pulse_club"]),
        shrink=u * np.minimum(1, np.sqrt(12 / rd)),
        close=u * balance,
        toss=u * ~balance,
        tail=u * (rd <= 18),
        responsive=u * 2 ** (-np.maximum(0, rd - 12) / 8),
    )
    for k, amount in [(2, 0.02), (3, 0.03), (5, 0.05), (8, 0.08)]:
        out[f"cap{k}"] = u.clip(-amount, amount)
        out[f"soft{k}"] = amount * np.tanh(u / amount)
    out["conflict"] = u * ((b["hit_ct"] * u) > 0)
    return {"robust_" + k: v for k, v in out.items()}


def prices(g):
    f = pressure(g)
    m = context(g)
    for src in ("hit", "kill"):
        for key, v in m.items():
            if key.startswith(src + "_"):
                f[src + "_control_" + key[len(src) + 1 :]] = v
    out = {}
    for k, v in f.items():
        if not any(filter0 in k for filter0 in ("_heat_", "_later_", "_tempo_", "_early_")):
            out[k] = 4 * v
    now = f["hit_before"] * 4
    for name, v in dict(
        opening=now,
        smaller=now * 0.5,
        larger=now * 1.5,
        reverse=-now,
        twice=2 * now,
        mild=now * 0.75,
        pause=now * ~g["critical"],
        tempo=f["kill_tempo_twice"],
        later=f["hit_later_twice"],
        pressure=now + f["kill_tempo_twice"],
        condition=now * ~g["critical"] + f["kill_tempo_twice"],
        adjust=f["hit_adjust"],
        rawclock=f["hit_per"],
    ).items():
        out[name] = v
    fields = variants(g)
    for k, v in fields.items():
        out["pulse_" + k] = 2 * v
    out["half_pulse"] = fields["busy"]
    return out


def report(g, s, policy, b, rows):
    f = g["frame"]
    y = g["y"]
    loss = {k: dict(win=(v - y) ** 2) for k, v in b.items()}
    for label, mask in sample(g).items():
        if f.series[mask].nunique() < 2:
            continue
        if s != "strict" and label not in ("all", "r1_12", "r13_24"):
            continue
        if policy == "review" and label not in ("all", "r1_12", "r13_24", "r1_14", "other_map"):
            continue
        tests = [("narrow", "opening"), ("narrow", "pressure"), ("narrow", "pulse_busy"), ("opening", "pulse_busy")]
        if label == "all":
            keep = [
                "hit_cross",
                "hit_fade",
                "hit_skip",
                "hit_same",
                "hit_side",
                "hit_first",
                "hit_late",
                "kill_before",
                "hit_middle",
                "hit_t",
                "hit_ct",
                "smaller",
                "larger",
                "hit_duel",
                "hit_incidence",
                "hit_silent",
                "tempo",
                "adjust",
                "later",
                "hit_actor",
                "hit_wrong",
            ]
            keep += [
                "pulse_t_busy",
                "pulse_ct_busy",
                "robust_low",
                "robust_high",
                "robust_cover",
                "robust_scene",
                "robust_shrink",
                "robust_cap8",
                "cue_turn",
                "cue_advance",
                "cue_before",
                "cue_wrong",
                "cue_in_range",
                "cue_source_shift",
                "cue_gun",
                "cue_sound",
                "cue_emitted",
            ]
            if s == "strict" and policy == "clock":
                keep = [k for k in b if k != "narrow"]
            tests += [("narrow", k) for k in keep if k in b]
            tests += [
                (k, "opening")
                for k in [
                    "hit_cross",
                    "hit_side",
                    "kill_before",
                    "hit_skip",
                    "hit_duel",
                    "hit_incidence",
                    "hit_first",
                    "smaller",
                    "larger",
                    "hit_raw",
                ]
            ]
            tests += [
                ("pulse_" + k, "pulse_busy")
                for k in (
                    "t_busy",
                    "ct_busy",
                    "any",
                    "shift",
                    "stale",
                    "together",
                    "many",
                    "multi",
                    "club",
                    "skip",
                    "freeze",
                    "decay",
                    "quiet",
                    "prolong",
                    "attacker",
                    "victim",
                )
            ]
        tests = list(dict.fromkeys(tests))
        result = []
        compare(result, s, policy, label, f, loss, tests, mask)
        w = weights(f[mask]) if policy == "review" else np.full(mask.sum(), 1 / mask.sum())
        cal = {k: calibrate(y[mask], b[k][mask], w) for k in set(i for pair in tests for i in pair)}
        for a in result:
            before = cal[a["ref"]]
            after = cal[a["model"]]
            rows.append(
                dict(
                    split=s,
                    policy=policy,
                    scope=label,
                    n=a["n"],
                    series=a["series_n"],
                    demos=len(np.unique(g["code"][g["idx"][mask]])),
                    rounds=len(np.unique(g["idx"][mask])),
                    ref=a["ref"],
                    model=a["model"],
                    base=a["base"],
                    score=a["score"],
                    gain=a["gain"],
                    low=a["series_low"],
                    high=a["series_high"],
                    omit=a["series_omit_min"],
                    up=a["series_up"],
                    ref_bias=before["bias"],
                    ref_ece=before["ece10"],
                    bias=after["bias"],
                    ece=after["ece10"],
                )
            )


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    rows = []
    for s in z["flags"]:
        g = source(z, s)
        offset = prices(g)
        offset.update(robust(g, offset))
        audit(g, offset)
        coverage(g, s, rows)
        delta, loss = personal(g, offset)
        compare_contacts(g, s, loss, rows)
        offset.update(delta)
        offset.update(auditory(g))
        for policy in ("clock", "review"):
            b = evaluate(g, s, policy, offset)
            np.savez(OUT / f"juniperstart-{s}-{policy}-local.npz", r=g["r"], **b)
            report(g, s, policy, b, rows)
            if policy == "clock":
                timing(g, s, b, rows)
    frame = pd.DataFrame(rows)
    frame["task"] = frame["task"].fillna("win")
    frame.to_csv(OUT / "juniperstart.csv", index=False, float_format="%.9f")
    print(
        frame[(frame.scope == "all") & (frame.model == "pulse_busy") & (frame.ref == "narrow")][
            ["split", "policy", "score", "gain", "low", "high", "ref_ece", "ece"]
        ]
    )


if __name__ == "__main__":
    main()

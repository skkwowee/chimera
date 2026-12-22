"""Aragonite. Can the last defender outlast a rush to plant C4?

Development only. Use Orpiment's preplant injury clocks and 16 casualty
probabilities at wound +250 ms. Over the next 20 s, predict first
plant, T elimination win without a plant, CT denial without a plant,
or an open round. Count time expiry with CT denials. Primary comparison
is strict T elimination Brier for the reach model against direct with
identical inputs. Reach first forecasts whether the offense gets a plant
or clears the defense by the deadline, then whether it clears first.
Lead uses the reach estimate, finish instead fits the elimination
event directly, followed by plant among remaining cases. Fixed uses
Orpiment's plant forecast and then elimination if no plant. All three
split the remainder into a CT denial or open. An exploratory fourth
fit, pooled, retains the direct sweep and Orpiment plant marginals
and shrinks both proportionally where they exceed unit mass together.
It was added after inspecting these two marginal scores. Win estimates
average an existing scenario forecast and the new model, where T
wins a sweep, loses a denial, uses Orpiment's win model conditional
on planting, and has a separate logistic win fit if still open.
Round effects and control contrasts are exploratory.

Threat over each surviving target combines distance, aim, estimated
visibility and readiness. Compare side averages to the least exposed
survivor on each side. Projection is a straight quarter-second velocity
extended one second, with no attempt to pathfind around intervening
walls. C4 holder and zone are measured at the read. C4 selection uses
only exact impact labels from kit and must match the current holder.
Reported sound and sight do not establish knowledge, intent or cause.
All geometry is spectator-only.

Each fold standardizes on the realized casualty branch of training
clocks only. X contains no future events. Held forecasts enumerate the
scenarios and integrate every probability before scoring. One more
loss per side at most outside the duel, averaged uniformly over eligible
players. No early classification based on eventual casualties or plants.
Uncertainty resamples series at fixed predictions. Clocks can overlap.
"""

import time

import numpy as np
import pandas as pd
from anglesitebank16 import load
from anglesitecue16 import score
from competition16 import degrees
from gapfresh16 import rotate
from orpimentbank16 import OUT
from orpimentfeatures16 import board
from orpimentscore16 import CARGO, PRICE, REACH, gather
from rhodonitecue16 import development, expit, groups, logistic

FILE = OUT / "aragonitecue.csv"
T = slice(None, 5)
CT = slice(5, None)
CORE = (0, 1, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 18, 20, 23, 25)
REG = 32


def inputs(z, key):
    live = z["live"]
    n = len(live)
    row = np.arange(n)[:, None]
    w = np.where(z["valid"][:, :, None], z["remain"], live[:, None])
    t = w[:, :, T]
    ct = w[:, :, CT]
    team = board(z, "race")[:, :, CORE].astype(float)
    if key == "material":
        return team
    x = z["cur"]
    old = z["old"]
    peer = np.where(live, rotate(live), np.arange(10))
    site = z["dist"][:, 1]
    path = z["dist"][:, {"still": 1, "reverse": 3, "shift": 4}.get(key, 2)]
    discount = np.exp(-(0.5 * (site + path)) / 750)
    # Current holder and their progress toward the closer site. The weighted
    # objective varies by scenario, with T concentration as fallback.
    here = z["item"][:, :, 0]
    active = (z["kit"][:, :, 12] == 3) & here
    if key == "wrong":
        active = active[row, peer]
        here = here[row, peer]
    if key == "no_c4":
        here = here & False
        active = active & False
    if key == "no_select":
        active = active & False
    holder = w * here[:, None]
    carrier = holder @ discount.transpose(0, 2, 1)
    offense = (t * z["support"][:, None, T]) @ discount[:, :, T].transpose(0, 2, 1)
    defense = (ct * z["support"][:, None, CT]) @ discount[:, :, CT].transpose(0, 2, 1)
    tilt = offense + 2 * carrier
    p = expit(2 * (tilt[:, :, 0] - tilt[:, :, 1]))

    def mean(a):
        return p * a[:, :, 0] + (1 - p) * a[:, :, 1]

    near = np.exp(-site.min(1) / 270)
    in_site = (holder * z["item"][:, None, :, 2]).sum(2)
    chosen = (holder * active[:, None]).sum(2)
    pressure = mean(offense - defense)
    now = site.min(1)
    moving = ((now - path.min(1)) / 220).clip(-1, 1)
    extra = [
        mean(offense),
        mean(defense),
        pressure,
        mean(offense * defense),
        np.abs(tilt[:, :, 0] - tilt[:, :, 1]),
        holder.sum(2),
        carrier.max(2),
        (holder * near[:, None]).sum(2),
        (holder * moving[:, None]).sum(2),
        in_site,
        chosen,
        in_site * chosen,
        (t * moving[:, None, T] * near[:, None, T]).sum(2),
        (ct * moving[:, None, CT] * near[:, None, CT]).sum(2),
    ]
    if key == "site":
        return np.concatenate([team, np.stack(extra, -1)], 2)
    pos = x[:, :, :3]
    velocity = (pos - old[:, :, :3]) * 4
    if key == "still":
        velocity = velocity * 0
    if key == "reverse":
        velocity = -velocity
    if key == "shift":
        velocity = velocity[row, peer]
    view = x.copy()
    if key == "past":
        view[:, :, 3:5] = old[:, :, 3:5]
    if key == "swap":
        view[:, :, 3:5] = x[row, peer, 3:5]
    gaze = np.exp(-degrees(view) / 16)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    rays = z["seen"] * ready[:, :, None]
    if key == "range":
        rays = rays * 0
        gaze = gaze * 0
    reports = z["reports"]
    if key == "ear":
        reports = reports[row, peer]
    cues = reports[:, :, :, :, 2].max((2, 3))
    turn = reports[:, :, :, :, 4].max((2, 3))
    if key in ("mute", "range"):
        cues = cues * 0
        turn = turn * 0

    def distances(v):
        return np.linalg.norm(v[:, T, None] - v[:, None, CT], axis=-1)

    previous = distances(pos)
    future = distances(pos + velocity)
    close = np.exp(-previous / 860)
    after = np.exp(-future / 860)
    for a, b, origin, target in [(T, CT, t, ct), (CT, T, ct, t)]:
        exposed = rays[:, a, b]
        alignment = gaze[:, a, b]
        threat = after * (0.65 + 0.35 * alignment) + exposed * (0.25 + 0.50 * alignment)
        # Average incoming pressures over the hypothetical targets.
        # Non-duelist deaths are fractional assignments.
        power = origin * z["support"][:, None, a]
        total = target.sum(2).clip(1)

        def avg(v, target=target, total=total):
            return (v * target).sum(2) / total

        force = power @ threat
        at_risk = 1 - np.exp(-force)
        hunt = power @ (after - close)
        contact = power @ (exposed * alignment)
        room = power @ close
        signal = (power * (cues[:, None, a] + turn[:, None, a])) @ after
        extra.extend([avg(room), avg(hunt), avg(contact), avg(at_risk), avg(signal)])
        if key != "mean":
            # Max remaining safety proxy, weighting uncertain survivors.
            extra.extend(
                [(target * (1 - at_risk)).max(2), (target * np.exp(-room)).max(2), (target * np.exp(-contact)).max(2)]
            )
        close = close.transpose(0, 2, 1)
        after = after.transpose(0, 2, 1)
    out = np.concatenate([team, np.stack(extra, -1)], 2)
    assert np.isfinite(out).all()
    return out


def prior(z, s):
    a = gather(PRICE, z, s)
    b = gather(REACH, z, s)
    with np.load(CARGO) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        plant = (b["full_plant"] + b["direct_plant"] + f[s]) / 3
    q = b["full"]
    law = np.c_[q[:, 0], q[:, 1], q[:, 2] + q[:, 3], q[:, 4]]
    old = (a["old"] + ((plant * a["yes"] + (1 - plant) * a["no"]) * z[s]).sum(1)) / 2
    if s == "strict":
        np.testing.assert_allclose(((z["win"] - old) ** 2).mean(), 0.147100358, atol=1.0e-8)
    return dict(plant=plant, yes=a["yes"], old=a["old"], prior=old, law=law)


def fit(z, s, cv, features, p, complete):
    # Alternate sequence uses the original Orpiment plant estimate. Then
    # predict a T elimination win among no-plant clocks. Restrict impossible
    # events only within that branch. A plant can precede the short casualty
    # horizon. Deny vs open is conditional on neither T event. A round cannot
    # remain open past the preplant clock.
    n = len(features)
    law = z[s]
    target = z["case"]
    plant = target == 0
    sweep = target == 1
    deny = (target == 2) | (target == 3)
    open_ = target == 4
    offense = plant | sweep
    r = np.arange(n)
    train = features[r, z["truth"]]
    ct0 = features[:, :, CORE.index(11)] > 0
    t0 = features[:, :, CORE.index(10)] > 0
    assert not ((z["time"] >= 95) & open_).any()
    assert not ((~plant) & ct0[r, z["truth"]] & ~sweep).any()
    assert not ((~plant) & t0[r, z["truth"]] & ~deny).any()
    out = {}
    for a, b in zip(*cv, strict=True):
        m = train[a].mean(0)
        sd = train[a].std(0).clip(0.05)
        x = np.c_[np.ones(a.sum()), ((train[a] - m) / sd).clip(-5, 5)]
        v = np.concatenate([np.ones((b.sum(), 16, 1)), ((features[b] - m) / sd).clip(-5, 5)], 2)

        def est(y, condition=None, x=x, v=v, a=a):
            ix = condition[a] if condition is not None else slice(None)
            return expit(v @ logistic(x[ix], y[a][ix], penalty=REG))

        def put(k, q, b=b):
            if q.ndim == 2:
                out.setdefault(k, np.zeros(n))[b] = (q * law[b]).sum(1)
            else:
                out.setdefault(k, np.zeros((n, 4)))[b] = (q * law[b, :, None]).sum(1)

        fast = est(sweep)
        move = est(offense)
        pick = est(sweep, offense)
        put("direct", fast)
        put("reach", move * pick)
        put("attack", move)
        if not complete:
            continue
        close = est(sweep, ~plant)
        close = np.where(ct0[b], 1, np.where(t0[b], 0, close))
        block = est(deny, ~offense)
        block = np.where((z["time"][b, None] >= 95) | t0[b], 1, block)
        after = est(z["win"], open_)
        rest = est(z["win"], ~plant)
        win = est(z["win"])
        other = est(plant, ~sweep)
        fixed = p["plant"][b]
        scale = np.maximum(fixed + fast, 1.0)
        put("raw", win)
        put("separate", fixed * p["yes"][b] + (1 - fixed) * rest)
        for typ, pl, el in [
            ("lead", move * (1 - pick), move * pick),
            ("finish", (1 - fast) * other, fast),
            ("fixed", fixed, (1 - fixed) * close),
            ("pooled", fixed / scale, fast / scale),
        ]:
            ongoing = (1 - pl - el) * (1 - block)
            put("phase_" + typ, np.stack([pl, el, (1 - pl - el) * block, ongoing], 2))
            put("win_" + typ, pl * p["yes"][b] + el + ongoing * after)
    if complete:
        for k in ("lead", "finish", "fixed", "pooled"):
            q = out["phase_" + k]
            np.testing.assert_allclose(q.sum(1), 1, atol=1.0e-6)
            assert q.min() > -1.0e-7
            assert (q[:, 1] < out["win_" + k] + 1.0e-6).all()
        np.testing.assert_allclose(out["phase_lead"][:, 1], out["reach"])
    return out


def calls(rows, z, frame, s, label, k, q):
    # First crossing of the named alert type in each round.
    sweep = label == "sweep"
    truth = z["case"] == (1 if sweep else 0)
    valid = len(np.unique(z["r"][truth]))
    for cut in (0.20, 0.40, 0.60) if sweep else (0.65, 0.8):
        picks = np.flatnonzero(q >= cut)
        ij = picks[np.unique(z["r"][picks], return_index=True)[1]]
        if not len(ij):
            continue
        ok = truth[ij]
        hit = ij[ok]
        lead = z["clock"][hit] / 64
        where = z["case"][ij]
        rows.append(
            dict(
                split=s,
                scope="first_call",
                target=label,
                model=k,
                threshold=cut,
                clocks=len(ij),
                rounds=len(ij),
                mean_pred=q[ij].mean(),
                rate=ok.mean(),
                hits=ok.sum(),
                miss=(~ok).sum(),
                planted=(where == 0).sum(),
                swept=(where == 1).sum(),
                denied=np.isin(where, [2, 3]).sum(),
                open=(where == 4).sum(),
                positive_rounds=valid,
                coverage=len(ij) / len(np.unique(z["r"])),
                recall=ok.sum() / valid,
                T_win_rate=z["win"][ij].mean(),
                median_lead_s=np.median(lead) if ok.sum() else np.nan,
                one_s=(lead >= 1).sum(),
                five_s=(lead >= 5).sum(),
            )
        )
        if s == "strict" and k == "hunt_finish" and cut in (0.4, 0.8):
            for kind in (0, 1, 2, 4):
                cand = ij[where == kind]
                if len(cand) == 0:
                    continue
                # Favor examples with time to narrate the approaching event.
                long = cand[z["clock"][cand] >= 320]
                if len(long):
                    cand = long
                j = cand[q[cand].argmax()]
                rec = frame.iloc[j]
                item = z["item"][j, :, 0]
                impact = (z["kit"][j, :, 12] == 3) & item
                src = z["cur"][j, :5, :3]
                dst = z["cur"][j, 5:, :3]
                dist = np.linalg.norm(src[:, None] - dst[None], axis=2)
                far = dist[z["live"][j, :5]][:, z["live"][j, 5:]].min(0).max()
                print(
                    "example",
                    label,
                    rec.demo,
                    "R",
                    rec["round"],
                    "tick",
                    z["tick"][j],
                    "forecast",
                    round(q[j], 3),
                    "actual",
                    ("plant", "sweep", "CT wipe", "time", "open")[kind],
                    "lead",
                    z["clock"][j] / 64,
                    "live",
                    z["live"][j, :5].sum(),
                    z["live"][j, 5:].sum(),
                    "farthest",
                    round(far),
                    "holder",
                    np.flatnonzero(item) + 1,
                    "selected",
                    impact.any(),
                    "in zone",
                    (item & z["item"][j, :, 2]).any(),
                    "T win",
                    z["win"][j],
                )


def compare(rows, z, frame, s, p, bank):
    target = np.eye(4)[np.choose(z["case"], [0, 1, 2, 2, 3])]
    phases = {"orpiment": p["law"]}
    wins = {"orpiment": p["prior"], "old": p["old"]}
    for k, q in bank.items():
        if "phase_finish" not in q:
            continue
        for typ in ("finish", "lead", "fixed", "pooled"):
            phases[k + "_" + typ] = q["phase_" + typ]
        for typ in ("raw", "separate", "win_lead", "win_finish", "win_fixed", "win_pooled"):
            wins[k + "_" + typ] = (p["old"] + q[typ]) / 2

    def contrasts(methods, focus, extra=()):
        return [(k, focus) for k in methods if k != focus] + list(extra)

    pc = contrasts(
        phases,
        "hunt_finish",
        [
            ("orpiment", "hunt_fixed"),
            ("site_fixed", "hunt_fixed"),
            ("orpiment", "hunt_pooled"),
            ("hunt_fixed", "hunt_pooled"),
            ("orpiment", "hunt_lead"),
            ("site_lead", "hunt_lead"),
        ],
    )
    wc = contrasts(
        wins,
        "hunt_win_finish",
        [
            ("orpiment", "hunt_win_fixed"),
            ("orpiment", "hunt_win_lead"),
            ("orpiment", "hunt_win_pooled"),
            ("hunt_win_fixed", "hunt_win_pooled"),
            ("hunt_raw", "hunt_win_lead"),
            ("hunt_separate", "hunt_win_fixed"),
        ],
    )
    score(rows, z, frame, s, "phase", target, phases, pc)
    score(rows, z, frame, s, "round", z["win"].astype(float), wins, wc)
    for idx, label in enumerate(("plant", "sweep", "deny", "open")):
        guesses = {k: v[:, idx] for k, v in phases.items()}
        if label == "plant":
            guesses["orpiment_blend"] = (z[s] * p["plant"]).sum(1)
            cc = pc + [("orpiment_blend", "hunt_finish")]
        else:
            cc = pc
        score(rows, z, frame, s, label, target[:, idx], guesses, cc)
        if idx < 2:
            for k in ("orpiment", "hunt_finish", "site_finish", "hunt_lead", "hunt_fixed"):
                calls(rows, z, frame, s, label, k, guesses[k])
    primary = {k + "_" + t: q[t] for k, q in bank.items() for t in ("direct", "reach")}
    primary["orpiment"] = p["law"][:, 1]
    pairs = [("hunt_direct", "hunt_reach")] + [
        (k + "_" + t, "hunt_" + t) for k in bank if k != "hunt" for t in ("direct", "reach")
    ]
    pairs.extend([("orpiment", "hunt_direct"), ("orpiment", "hunt_reach")])
    score(rows, z, frame, s, "sweep_control", target[:, 1], primary, pairs)
    attack = {k: q["attack"] for k, q in bank.items()}
    attack["orpiment"] = p["law"][:, :2].sum(1)
    score(rows, z, frame, s, "plant_or_sweep", target[:, :2].sum(1), attack, contrasts(attack, "hunt"))


def main():
    z = load()
    assert len(z["r"]) == 7201
    assert ((np.diff(z["r"]) != 0) | (np.diff(z["tick"]) >= 0)).all()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    rows = []
    splits = dict(groups(d, dict(r=z["r"], frame=frame)))
    priors = {s: prior(z, s) for s in splits}
    bank = {s: {} for s in splits}
    for k in (
        "hunt",
        "site",
        "range",
        "mean",
        "material",
        "still",
        "reverse",
        "shift",
        "past",
        "swap",
        "no_c4",
        "wrong",
        "no_select",
        "mute",
        "ear",
    ):
        st = time.monotonic()
        x = inputs(z, k)
        for s, cv in splits.items():
            if s != "strict" and k not in ("hunt", "site", "range", "mean", "no_c4"):
                continue
            full = k in ("hunt", "site", "range", "mean", "no_c4", "wrong", "no_select")
            bank[s][k] = fit(z, s, cv, x, priors[s], full)
        print(k, round(time.monotonic() - st, 2), flush=True)
    for s in splits:
        compare(rows, z, frame, s, priors[s], bank[s])
    result = pd.DataFrame(rows)
    result.to_csv(FILE, index=False, float_format="%.9f")
    show = result[
        (result.split == "strict")
        & (result.scope == "all")
        & result.ref.isin(["orpiment", "site_finish", "hunt_direct"])
        & result.model.isin(["hunt_reach", "hunt_direct", "hunt_finish", "hunt_win_finish", "hunt_fixed"])
    ]
    print(show[["target", "model", "ref", "base", "brier", "gain", "series_low", "series_high"]].to_string(index=False))


if __name__ == "__main__":
    main()

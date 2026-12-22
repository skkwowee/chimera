"""Aegirine. Who covers a wounded player while the gun is delayed?

Development only. Arfvedsonite preplant pauses two seconds after a
qualifying hit. Among its surviving injured slots, take the latest
eligible hit per slot. Retain a living attacker and at least one living
teammate. A reading is a pause-victim pair. Distinct is the first
Arfvedsonite reading for each round, victim and hit tick. First takes
the earliest eligible pause by round within each subset, using the
lower victim slot on ties. Overlapping examples may repeat an outcome.

Short requires a selected firearm, positive ammo, no reload flag and
an estimated wait over 16 ticks. Busy fails the firearm, ammo or
reload test. Active is their union. Ready has a loaded firearm with
at most one tick of wait. See Arfvedsonite for attack clocks. LOS
asks whether any living teammate has a current unflashed head or
trunk sightline to the original attacker using map and smoke proxies.
Covered also requires a loaded teammate with score above .05. Score
is exp(-aim error in degrees / 12 - wait in ticks / 16) on such a line.
Passive requires no allied gun damage on this attacker since the hit.
Quiet also requires no gunfire by living teammates since the hit.
Turn requires such a covering line absent for that teammate 16 ticks
earlier. It can reflect either player's motion or a flash or smoke.

Cover64 asks whether a living teammate of the victim gun-damages this
specific attacker within 64 ticks after the pause, through round end.
Intercede additionally requires this to precede the next hit by that
attacker on this victim. Free requires preceding the victim's next
gunshot. Timely is restricted to Short and requires the hit strictly
before estimated availability, capped at a second. Punish asks for
an ally gun kill on this attacker in two seconds. Trade requires that
attacker killing the victim within two seconds followed by a gun kill
by a surviving teammate within 96 ticks. Death covers all causes in
two seconds. Survival extends to five seconds. Win uses victim side.
Only targets and reporting use events beyond the pause.

Refit Arfvedsonite ridge predictors on this subset. Plain includes the
victim's weapons, aim, threats, motion, and scene. Range adds attacker
and ally context. Context includes recent ally shots and hits on this
attacker. Contact adds ally-to-attacker angles, visibility, estimated
availability and return threats. Controls retrain with an earlier
snapshot, another live opponent, swapped allied angles and timers,
no geometry occlusion, no timers or no item restrictions. Lag_aim
keeps current positions and previous aim. Line has direct geometry
without aim or readiness. Dynamic adds aim and firing changes. Strict
excludes both teams, event, and map from training. Teams permits map.
Maps excludes the map. The fixed-prediction intervals resample series
and omit selection and refit uncertainty. Exploratory development
screens only. No validation or independent confirmation.

Identity takes the best-scoring teammate among at least two on
covered readings. Score is the fraction hitting the attacker within
a second. Nearest picks the teammate closest to that attacker.
Swapped picks the next live ally other than the victim, Pointed
ignores occlusion and timers. Injury and Round suffixes each retain
a first covered reading per injury or round. Alert counts one first
threshold crossing per round. Median lead uses only hits.

Round Brier compares T predictions at every pause. Hold transfers
.8 times Contact minus Context Cover64 as a T minus CT log-odds
shift onto reconstructed Crocidolite Flank. Pauses without eligible
victims keep Flank. Equal gives each round unit total weight.
Spectator replay only. Demo cues establish neither awareness nor
intent. Forecasts cannot isolate the causal value of support.
"""

import time

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import numpy as np
import pandas as pd
import riebeckitevalue16 as rb
from competition16 import degrees

FILE = c.OUT / "aegirinevalue.csv"


def sources(z):
    relay, _, _, entries = c.events(z)
    deltas, data, gr, _ = c.retreat(z, entries)
    roles = ar.actors(z, data)
    r, v, j, dt, extra, first = roles
    i = np.arange(10)
    friends = (v[:, None] // 5 == i // 5) & (v[:, None] != i) & z["live"][r]
    survive = z["live"][r, j]
    use = survive & friends.any(1)
    print("living source", survive.sum(), "eligible", use.sum(), "different", first[use].sum())
    return tuple(x[use] for x in roles), relay, deltas


def aim(z, x, info, series, roles):
    r, v, j, dt, extra, first = roles
    n = len(r)
    a = np.arange(n)
    i = np.arange(10)
    live = z["live"][r]
    friends = (v[:, None] // 5 == i // 5) & (v[:, None] != i) & live
    remap = c.rotate(live)
    wrong = remap[a, j]
    swap = c.rotate(friends)
    pose = z["x"][r]
    ammo = np.nan_to_num(x[r, :, :, 8])
    fire = info["loaded"][r]
    earlier = info["prior_ready"][r]
    lag = series["wait"][r]
    prepared = fire * np.exp(-lag / 16)
    avail = info["ready"][r]
    lost = (~fire) | (lag > 16)
    active = lost[a, v]
    lagged = fire[a, v] & (lag[a, v] > 16)
    fired = z["activity"][r, :, 0]
    at = z["tick"][r] - dt
    with np.load(c.OUT / "popfire-local.npz") as f:
        row, e = c.window(f["events"], z["r"][r], z["tick"][r] - 192, 192)
    assert (e[:, 1] <= z["tick"][r[row]]).all()

    def count(mask):
        out = np.zeros((n, 10), float)
        take = mask & (e[:, 2] >= 0) & (e[:, 4] == 1)
        np.add.at(out, (row[take], e[take, 2]), 1)
        return out

    late = e[:, 1] > at[row]
    shots = count((e[:, 5] == 2) & late)
    before = count((e[:, 5] == 2) & ~late & (e[:, 1] > at[row] - 16))
    recent = count((e[:, 5] == 2) & (e[:, 1] > z["tick"][r[row]] - 16))
    hurt = (e[:, 5] == 0) & (e[:, 6] > 0)
    tagged = count(hurt & late & (e[:, 3] == j[row]))
    pretag = count(hurt & ~late & (e[:, 3] == j[row]))
    other = count(hurt & late & (e[:, 3] != j[row]))

    def measure(p):
        cur = pose[:, p]
        eye = cur[:, :, :3]
        d = c.norm(eye[:, :, None] - eye[:, None])
        deg = degrees(cur)
        line = z["seen"][r, p] & (cur[:, :, 14, None] <= 0)
        return d, deg, line

    dist, yaw, seen = measure(0)
    old_dist, old_yaw, old_seen = measure(1)
    move = (dist - old_dist) / 55

    def take(w, k=j):
        return w[a, :, k]

    def peak(w, m=friends):
        return np.where(m, w, 0).max(1)

    def bulk(w, m=friends):
        return np.where(m, w, 0).sum(1)

    def block(*args):
        return np.stack(args, -1).astype(float)

    danger = seen[a, j, v] * np.exp(-yaw[a, j, v] / 12.0)
    own = seen[a, v, j] * np.exp(-yaw[a, v, j] / 12.0)

    def dist_features(k):
        d = take(dist, k)
        closeness = np.exp(-d / 600)
        retreat = take(move, k).clip(-2, 2)
        ally = take(dist, v)
        approach = take(move, v).clip(-2, 2)
        return block(
            peak(closeness),
            bulk(closeness),
            peak(np.exp(-ally / 600)),
            peak(-retreat),
            peak(retreat),
            peak(-approach),
            peak(closeness * fire),
            peak(closeness * recent.clip(0, 1)),
            bulk(fire),
            bulk(avail),
            bulk(shots > 0),
        )

    def opportunity(k=j, prior=False, borrow=False, style="actual"):
        relative = old_yaw if prior else yaw
        walls = old_seen if prior else seen
        length = old_dist if prior else dist
        d = take(length, k)
        line = take(walls, k)
        face = np.exp(-take(relative, k) / 12.0)
        reverse = walls[a, k] * np.exp(-relative[a, k] / 12.0)
        load = earlier if prior else prepared
        if style == "physical":
            load = np.ones_like(load)
        if style == "loaded":
            load = fire
        if style == "wrong_clock":
            load = load[a[:, None], swap]
        if borrow or style == "prior_aim":
            angles = pose[a[:, None], int(prior), swap, 3:5] if borrow else pose[:, 1, :, 3:5]
            yaw_ = np.deg2rad(angles[:, :, 0])
            pitch = np.deg2rad(angles[:, :, 1])
            f = np.stack([np.cos(yaw_) * np.cos(pitch), np.sin(yaw_) * np.cos(pitch), -np.sin(pitch)], 2)
            cur = pose[:, int(prior)]
            diff = cur[a, k, None, :3] - cur[:, :, :3]
            diff[:, :, 2] += 45 - 14 * cur[a, k, None, 11] - (64 - 18 * cur[:, :, 11])
            theta = np.rad2deg(np.arccos((c.unit(diff) * f).sum(2).clip(-1, 1)))
            face = np.exp(-theta / 12)
            if borrow:
                load = load[a[:, None], swap]
        if style == "line":
            face = np.ones_like(face)
            reverse = walls[a, k].astype(float)
            load = np.ones_like(load)
        if style == "no_walls":
            line = np.ones_like(line)
        cone = face * line
        power = cone * load
        stretch = np.exp(-d / 600)
        return block(
            peak(face),
            peak(line),
            bulk(line),
            peak(cone),
            bulk(cone),
            peak(power),
            bulk(power),
            peak(load * line),
            peak(load * stretch * face),
            peak(reverse),
            peak(reverse * cone),
            peak(power * (1 - reverse)),
            peak(power) * danger,
            peak(power) * active,
            peak(power) * (~active),
        ), power

    direct, weight = opportunity()
    front = seen[a, j, v]
    actor = block(
        own,
        danger,
        front,
        seen[a, v, j],
        np.exp(-dist[a, j, v] / 600),
        move[a, j, v].clip(-2, 2),
        old_seen[a, j, v],
        old_seen[a, v, j],
        np.exp(-yaw[a, v, j] / 15),
        np.exp(-yaw[a, j, v] / 15),
        pose[a, 0, j, 5] / 100,
        pose[a, 0, j, 6] / 100,
        pose[a, 0, j, 7] / 4500,
        fire[a, j],
        prepared[a, j],
        prepared[a, v],
        active,
        lagged,
        shots[a, v].clip(0, 4),
        shots[a, j].clip(0, 4),
        tagged[a, v] > 0,
        pretag[a, v] > 0,
        (fired[a, j] < 10),
        lag[a, j] / 64,
        ammo[a, 0, j].clip(0, 30) / 30,
    )
    history = block(
        peak(tagged > 0),
        bulk(tagged > 0),
        peak(pretag > 0),
        peak(before > 0),
        peak(recent > 0),
        peak(shots.clip(0, 4)),
        peak(other > 0),
        peak(np.exp(-fired / 12)),
        bulk(shots > 0),
        peak((fired <= dt[:, None]) & (before == 0)),
        peak((shots == 0) & (before > 0)),
    )

    def response(k=j):
        sight = take(seen, k)
        face = np.exp(-take(yaw, k) / 15.0) * sight
        old = np.exp(-take(old_yaw, k) / 15.0) * take(old_seen, k)
        turn = (face - old).clip(0)
        leave = (old - face).clip(0)
        return block(
            peak(turn),
            peak(leave),
            peak(ready_turn := turn * prepared),
            peak(ready_turn * (shots > 0)),
            peak(face * (shots > 0)),
            peak(face * (recent > 0)),
            peak(face * (tagged > 0)),
            peak((face > 0.1) & (before == 0) & (shots > 0)),
            peak(leave * active[:, None]),
        )

    features = dict(
        actor=actor,
        distance=dist_features(j),
        history=history,
        cover=direct,
        old=opportunity(prior=True)[0],
        other=opportunity(wrong)[0],
        borrow=opportunity(borrow=True)[0],
        clock=opportunity(style="wrong_clock")[0],
        physical=opportunity(style="physical")[0],
        loaded=opportunity(style="loaded")[0],
        no_walls=opportunity(style="no_walls")[0],
        line=opportunity(style="line")[0],
        lag_aim=opportunity(style="prior_aim")[0],
        response=response(),
    )
    active_cover = peak(weight) > 0.05
    line = take(seen)
    face = np.exp(-take(yaw) / 12.0)
    ready_line = (weight > 0.05) & friends
    best = np.argmax(np.where(friends, weight, -1), axis=1)
    masks = dict(
        all=np.ones(n, bool),
        active=active,
        short=lagged,
        ready=avail[a, v],
        fast=fire[a, v] & (lag[a, v] > 1) & ~lagged,
        busy=~fire[a, v],
        soon=~avail[a, v],
        danger=danger > 0.05,
        source=front,
        fresh=extra[:, 2] > 0,
        distinct=first,
        wrong=j != wrong,
        swap=friends.sum(1) > 1,
        LOS=peak(line) > 0,
        covered=active_cover,
        open=peak(line * face) > 0.05,
        passive=peak(tagged) == 0,
        turn=peak(weight * (take(old_seen) == 0)) > 0.05,
        prev=peak(tagged) > 0,
        quiet=(peak(shots) == 0) & (peak(tagged) == 0),
    )
    masks.update(
        unique_active=first & active,
        unique_short=first & lagged,
        clean_active=active & masks["passive"],
        prior_none=peak(take(old_seen)) == 0,
    )
    args = dict(
        victim_delay=lag[a, v],
        best=best,
        friends=friends,
        weight=weight,
        ready_line=ready_line,
        friend_line=line & friends,
        angle=face,
        old=take(old_seen) * np.exp(-take(old_yaw) / 12.0),
        tags=tagged,
        shots=shots,
        tight=take(dist),
        focus=danger,
        wrong=wrong,
        alternative=swap,
        prior=old_seen[a, j, v],
    )
    print("masks", {k: int(h.sum()) for k, h in masks.items()})
    print("active", {k: int((h & active).sum()) for k, h in masks.items()})
    return features, masks, args


def labels(z, roles, data):
    r, v, j, dt, _, _ = roles
    n = len(v)
    with np.load(c.OUT / "popfire-local.npz") as f:
        row, e = c.window(f["events"], z["r"][r], z["tick"][r], 320)
    rr, tt, who, to, gun, kind, amount = e.T
    lag = tt - z["tick"][r[row]]
    assert (lag > 0).all() and (lag <= 320).all()
    valid = (who >= 0) & (to >= 0) & (gun == 1) & (who // 5 != to // 5)
    ally = data["friends"][row, who]
    attacker = who == j[row]
    victim = to == v[row]
    source = to == j[row]
    shot = valid & (kind == 0) & (amount > 0)
    killed = valid & (kind == 1)

    def first(mask):
        h = np.full(n, 999)
        np.minimum.at(h, row[mask], lag[mask])
        return h

    def matrix(mask):
        h = np.full((n, 10), 999)
        np.minimum.at(h, (row[mask], who[mask]), lag[mask])
        return h

    h = matrix(ally & shot & source)
    k = matrix(ally & killed & source)
    fire = matrix(ally & (gun == 1) & (kind == 2) & (who >= 0))
    helper = h.min(1)
    finish = k.min(1)
    repeat = first(shot & attacker & victim)
    due = first((kind == 1) & victim)
    fall = first(killed & attacker & victim)
    hurt = first(shot & victim)
    target = first(shot & source & (who == v[row]))
    a = np.arange(n)
    end = first(killed & source)
    ownshot = first((who == v[row]) & (kind == 2) & (gun == 1))
    labels = dict(
        cover16=helper <= 16,
        cover32=helper <= 32,
        cover64=helper <= 64,
        cover128=helper <= 128,
        intercede=(helper <= 64) & (helper < repeat),
        free=(helper <= 64) & (helper < ownshot),
        punish=finish <= 128,
        repeat=repeat <= 64,
        death=due <= 128,
        lost=fall <= 128,
        survival=due > 320,
        trade=(fall <= 128) & (finish > fall) & (finish - fall <= 96),
        win=z["win"][r] == (v < 5),
    )
    details = dict(
        helper=helper,
        finish=finish,
        h=h,
        k=k,
        fire=fire,
        source=end,
        victim=due,
        repeat=repeat,
        hurt=hurt,
        self=target,
        ownshot=ownshot,
        fall=fall,
        best=h[a, data["best"]],
    )
    print("tasks", {k: int(t.sum()) for k, t in labels.items()})
    assert (labels["cover64"] <= labels["cover128"]).all()
    return labels, details


def designs(panel, roles, parts):
    x, cols = ar.designs(panel, roles)
    v = x[:, cols["gated"]]
    core = np.column_stack([v, parts["actor"], parts["distance"]])
    keys = dict(plain=v, range=core)
    context = np.column_stack([core, parts["history"]])
    keys["context"] = context
    keys["contact"] = np.column_stack([context, parts["cover"]])
    base = context.shape[1]
    idx = {k: np.arange(a.shape[1]) for k, a in keys.items()}
    slots = [context, parts["cover"]]
    offset = base + parts["cover"].shape[1]
    for k in ("old", "other", "borrow", "physical", "loaded", "clock", "no_walls", "line", "lag_aim", "response"):
        h = parts[k]
        take = np.arange(offset, offset + h.shape[1])
        idx[k] = np.r_[idx["context"], take]
        if k == "response":
            idx["dynamic"] = np.r_[idx["contact"], take]
        slots.append(h)
        offset += h.shape[1]
    return np.column_stack(slots), idx


def profile(rows, z, frame, roles, masks, data, targets, outcome):
    r, v, j, dt, _, first = roles
    am = np.arange(len(v))
    ally = data["friends"]
    best = data["best"]
    swap = data["alternative"][am, best]
    near = np.where(ally, data["tight"], np.inf).argmin(1)
    prior = np.where(ally, data["old"], -1).argmax(1)
    pointed = np.where(ally, data["angle"], -1).argmax(1)
    actions = dict(targets)
    for tag, pick in [("best", best), ("nearest", near), ("swapped", swap), ("earlier", prior), ("pointed", pointed)]:
        when = outcome["h"][am, pick]
        actions[tag] = when <= 64
        actions[tag + "_first"] = (when <= 64) & (when == outcome["helper"])
        actions[tag + "_kill"] = outcome["k"][am, pick] <= 128
    actions.update(
        best_fire=outcome["fire"][am, best] <= 16,
        before_loss=(outcome["helper"] <= 64) & (outcome["helper"] < outcome["victim"]),
        ahead=(outcome["helper"] <= 64) & (outcome["helper"] < outcome["hurt"]),
        untouched=(outcome["helper"] <= 64) & (outcome["hurt"] > 64),
    )
    actions["timely"] = (outcome["helper"] < data["victim_delay"]) & (outcome["helper"] <= 64)
    cols = np.column_stack(list(actions.values()))
    scopes = dict(masks)
    for k in (
        "all",
        "active",
        "short",
        "busy",
        "ready",
        "soon",
        "distinct",
        "passive",
        "quiet",
        "danger",
        "swap",
        "turn",
    ):
        use = masks[k]
        scopes[k + "_cover"] = use & masks["covered"]
        scopes[k + "_none"] = use & ~masks["covered"]
    for tag in ("active", "short", "soon"):
        for k in ("distinct", "passive", "quiet", "swap", "turn", "danger", "LOS"):
            scopes[tag + "_" + k + "_cover"] = masks[tag] & masks[k] & masks["covered"]
    first_pause = np.zeros(len(v), bool)
    first_pause[np.unique(z["r"][r], return_index=True)[1]] = True
    scopes["round"] = first_pause
    scopes["round_cover"] = first_pause & masks["covered"]
    scopes["round_active_cover"] = first_pause & masks["active"] & masks["covered"]
    for tag in ("all", "active", "short", "ready", "passive", "quiet", "turn"):
        flag = masks[tag] & masks["covered"]
        chosen = np.flatnonzero(flag)
        by_round = np.zeros(len(v), bool)
        by_round[chosen[np.unique(z["r"][r[chosen]], return_index=True)[1]]] = True
        by_hit = np.zeros(len(v), bool)
        identity = np.column_stack([z["r"][r[chosen]], v[chosen], z["tick"][r[chosen]] - dt[chosen]])
        by_hit[chosen[np.unique(identity, axis=0, return_index=True)[1]]] = True
        scopes[tag + "_round"] = by_round
        scopes[tag + "_injury"] = by_hit
    for name, mask in scopes.items():
        if mask.sum() < 5:
            continue
        sub = frame.iloc[r[mask]]
        hist = cols[mask]
        intervals = c.intervals(sub, np.ones(len(sub)), hist)
        if name in (
            "active_cover",
            "short_cover",
            "active_distinct_cover",
            "active_passive_cover",
            "active_swap_cover",
            "active_quiet_cover",
            "turn_cover",
        ):
            print(
                "profile",
                name,
                mask.sum(),
                len(sub.series.unique()),
                dict(zip(actions, hist.sum(0).tolist(), strict=True)),
            )
        for i, key in enumerate(actions):
            if key == "timely" and not name.startswith("short"):
                continue
            if name not in (
                "covered",
                "active_cover",
                "short_cover",
                "swap_cover",
                "active_swap_cover",
                "turn_cover",
            ) and key not in (
                "cover16",
                "cover64",
                "intercede",
                "free",
                "punish",
                "death",
                "survival",
                "win",
                "best",
                "trade",
                "repeat",
                "ahead",
                "timely",
            ):
                continue
            rows.append(
                dict(
                    split="descriptive",
                    scope=name,
                    task=key,
                    model="observed",
                    n=mask.sum(),
                    positive=hist[:, i].sum(),
                    rounds=len(np.unique(z["r"][r[mask]])),
                    score=hist[:, i].mean(),
                    series_n=intervals["series_n"][i],
                    series_low=intervals["series_low"][i],
                    series_high=intervals["series_high"][i],
                )
            )
    for tag in ("all", "active", "short", "distinct", "active_injury", "active_round"):
        eligible = scopes[tag] & masks["swap"] & masks["covered"]
        hit = actions["best"][eligible]
        if len(hit) < 5:
            continue
        other = ["nearest", "swapped", "earlier", "pointed"]
        gain = hit[:, None] * 1.0 - np.column_stack([actions[k][eligible] for k in other])
        temp = c.intervals(frame.iloc[r[eligible]], np.ones(len(hit)), gain)
        for i, k in enumerate(other):
            rows.append(
                dict(
                    split="identity",
                    scope=tag,
                    task="cover64",
                    model="best",
                    ref=k,
                    n=len(hit),
                    score=hit.mean(),
                    base=actions[k][eligible].mean(),
                    gain=gain[:, i].mean(),
                    **{nm: arr[i] for nm, arr in temp.items()},
                )
            )


def assess(rows, z, frame, s, roles, targets, masks, fits):
    r = roles[0]
    for col, (target, actual) in enumerate(targets.items()):
        bank = {k: p[:, col] for k, p in fits.items()}
        c.assess(rows, dict(r=z["r"][r]), frame.iloc[r], s, target, actual, bank, ["contact"])
        if target not in ("cover64", "punish", "death", "win", "intercede"):
            continue
        names = ["contact", "context", "old", "other", "borrow", "physical", "clock", "line", "lag_aim", "dynamic"]
        for name, mask in masks.items():
            if name not in ("active", "short") and (s != "strict" or target != "cover64"):
                continue
            if name == "all":
                continue
            c.assess(
                rows,
                dict(r=z["r"][r[mask]]),
                frame.iloc[r[mask]],
                s,
                target + "_" + name,
                actual[mask],
                {k: bank[k][mask] for k in names},
                ["contact"],
            )


def alert(rows, z, frame, roles, targets, masks, fits, outcome):
    r = roles[0]
    pick = list(targets).index("cover64")
    y = targets["cover64"]
    for model in ("contact", "context", "physical", "other", "old"):
        p = fits[model][:, pick]
        for name in ("all", "active", "short", "passive", "quiet"):
            for cut in (0.1, 0.25, 0.5, 0.7):
                ids = np.flatnonzero(masks[name] & (p >= cut))
                ix = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
                if len(ix) < 5:
                    continue
                good = y[ix]
                lead = outcome["helper"][ix][good]
                rows.append(
                    dict(
                        split="strict",
                        scope=name,
                        task="alert",
                        model=model,
                        cut=cut,
                        n=len(ix),
                        rounds=len(np.unique(z["r"][r[masks[name]]])),
                        positive=good.sum(),
                        miss=(~good).sum(),
                        forecast=p[ix].mean(),
                        observed=good.mean(),
                        median_lead=np.median(lead) / 64 if good.any() else None,
                        punish=targets["punish"][ix].sum(),
                        deaths=targets["death"][ix].sum(),
                        wins=targets["win"][ix].sum(),
                    )
                )
        for g in range(6):
            ix = np.digitize(p, [0.05, 0.15, 0.3, 0.5, 0.7]) == g
            if ix.sum() < 10:
                continue
            rows.append(
                dict(
                    split="strict",
                    scope="all",
                    task="calibration",
                    model=model,
                    cut=g,
                    n=ix.sum(),
                    forecast=p[ix].mean(),
                    observed=y[ix].mean(),
                    positive=y[ix].sum(),
                )
            )


def round_test(rows, z, frame, s, roles, masks, data, series, targets, fits, base):
    r, v, j, dt, extra, first = roles
    sign = c.SIGN[v]
    n = len(base)

    def pool(w):
        return np.bincount(r, weights=w * sign, minlength=n)

    def risk(name, k):
        return fits[name][:, list(targets).index(k)]

    def diff(k, name="contact"):
        return risk(name, k) - risk("context", k)

    helper = data["weight"]
    best = data["best"]
    force = helper[np.arange(len(v)), best]
    near = series["near"][r, v]
    burst = diff("cover64")
    delta = dict(
        hold=pool(0.8 * burst),
        victim=pool(0.8 * burst * masks["active"]),
        early=pool(0.8 * diff("cover64", "old")),
        other=pool(0.8 * diff("cover64", "other")),
        wrong=pool(0.8 * diff("cover64", "borrow")),
        trade=pool(0.8 * diff("trade")),
        late=pool(0.8 * diff("cover128")),
        no_delay=pool(0.8 * diff("cover64", "physical")),
        no_timer=pool(0.8 * diff("cover64", "loaded")),
        convert=pool(0.8 * diff("punish")),
        free=pool(0.8 * diff("free")),
        keep=pool(0.8 * diff("intercede")),
        direct=pool(2 * diff("win")),
        blend=pool(0.4 * (burst + diff("punish") - diff("death"))),
        rollback=pool(-0.8 * burst),
        half=pool(0.4 * burst),
        double=pool(1.6 * burst),
        open=pool(0.4 * force),
        near=pool(0.8 * force * near),
        contact=pool(0.2 * masks["covered"]),
        active=pool(0.4 * masks["covered"] * masks["active"]),
        prior=pool(0.4 * masks["turn"]),
        tempo=pool(0.4 * (masks["covered"].astype(float) - masks["danger"])),
        urgent=pool(0.4 * (force - data["focus"]) * near),
        quiet=pool(0.8 * burst * masks["quiet"]),
        missed=pool(-0.2 * (~masks["covered"] & masks["danger"])),
        visible=pool(0.2 * masks["LOS"]),
        punished=pool(0.4 * (diff("punish") - diff("lost"))),
    )
    pred = {k: c.perturb(base, w) for k, w in delta.items()}
    pred.update(flank=base)
    y = z["win"]
    c.assess(rows, z, frame, s, "round", y, pred, ["hold"])
    c.equal(rows, z, frame, s, pred, "hold")
    if s == "strict":
        print("round", sorted((round(float(((p - y) ** 2).mean()), 8), k) for k, p in pred.items()))
        for name in ("active", "short", "covered", "danger", "distinct", "all"):
            m = np.bincount(r, weights=masks[name], minlength=n) > 0
            c.assess(
                rows,
                dict(r=z["r"][m]),
                frame.iloc[m],
                s,
                "round_" + name,
                y[m],
                {k: pred[k][m] for k in ("hold", "flank", "other", "early", "wrong", "direct", "half")},
                ["hold"],
            )
    return pred


def examples(z, frame, roles, masks, series, items, data, targets, outcome, fits, forecast):
    r, v, j, dt, extra, first = roles
    hit = targets["cover64"]
    col = list(targets).index("cover64")
    pred = fits["contact"][:, col]
    for scope in ("short", "busy", "turn", "danger", "quiet", "short_clean"):
        for valid in (True, False):
            flag = (masks["short"] & masks["passive"]) if scope == "short_clean" else masks[scope]
            subset = np.flatnonzero(first & masks["covered"] & masks["active"] & flag & (hit == valid))
            if len(subset) == 0:
                continue
            i = subset[pred[subset].argmax()]
            t = r[i]
            a = frame.iloc[t]
            k = data["best"][i]
            print(
                "case",
                scope,
                valid,
                a.pair,
                a["map"],
                a["round"],
                "tick",
                z["tick"][t],
                "hit",
                z["tick"][t] - dt[i],
                "shooter",
                j[i],
                "victim",
                v[i],
                "helper",
                k,
                "item",
                items[t, 0, v[i]],
                items[t, 0, k],
                "delay",
                series["wait"][t, v[i]],
                series["wait"][t, k],
                "forecast",
                round(fits["context"][i, col], 4),
                round(pred[i], 4),
                "tagged",
                data["tags"][i, k],
                "earlier",
                round(float(data["old"][i, k]), 4),
                "first",
                outcome["helper"][i],
                "named",
                outcome["best"][i],
                "named_kill",
                outcome["k"][i, k],
                "repeat",
                outcome["repeat"][i],
                "victim_death",
                outcome["victim"][i],
                "victim_shot",
                outcome["ownshot"][i],
                "T",
                round(forecast["flank"][t], 4),
                round(forecast["hold"][t], 4),
                int(z["win"][t]),
            )


def study(full=False):
    start = time.monotonic()
    z = c.sample()
    frame = c.development()[0].iloc[z["r"]].reset_index(drop=True)
    roles, relay, deltas = sources(z)
    r, v, j, dt, extra, first = roles
    x, items = ar.arsenal(z, frame)
    panel, info, series = ar.state(z, x, items)
    parts, masks, data = aim(z, x, info, series, roles)
    targets, outcome = labels(z, roles, data)
    matrix, cols = designs(panel, roles, parts)
    yy = np.column_stack(list(targets.values()))
    splits = dict(ar.groups(c.development()[0], dict(r=z["r"], frame=frame)))
    print("input", matrix.shape, time.monotonic() - start)
    for name, mask in masks.items():
        print(name, mask.sum(), (yy[mask].sum(0)))
    for name in ("active", "short", "busy", "ready", "soon", "all"):
        for field in ("covered", "LOS", "open", "danger", "passive", "quiet"):
            mask = masks[name] & masks[field]
            print("slice", name, field, mask.sum(), yy[mask].sum(0))
    rows = []
    profile(rows, z, frame, roles, masks, data, targets, outcome)
    if full:
        reference = rb.bases(z, frame, relay)
        earlier = pd.read_csv(c.FILE)
    for s, cv in splits.items():
        fits = ar.fit(matrix, cols, yy, cv, r)
        print(s, time.monotonic() - start)
        if s == "strict":
            for key, p in fits.items():
                print("risk", key, ((p - yy) ** 2).mean(0).round(6).tolist())
        assess(rows, z, frame, s, roles, targets, masks, fits)
        if s == "strict":
            alert(rows, z, frame, roles, targets, masks, fits, outcome)
        if not full:
            break
        base = c.perturb(reference[s], deltas["flank"])
        old = earlier.query("split == @s & scope == 'all' & task == 'win' & model == 'flank' & ref == 'relay'").iloc[0]
        np.testing.assert_allclose(np.mean((base - z["win"]) ** 2), old.score, atol=1e-9, rtol=0)
        forecast = round_test(rows, z, frame, s, roles, masks, data, series, targets, fits, base)
        if s == "strict":
            examples(z, frame, roles, masks, series, items, data, targets, outcome, fits, forecast)
    if full:
        pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")
    print("elapsed", time.monotonic() - start)


if __name__ == "__main__":
    study(True)

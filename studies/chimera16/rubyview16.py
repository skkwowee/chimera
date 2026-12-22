"""Ruby. Simultaneous friendly forecasts after a gun kill ties player counts.

Development only. One opposing gun death on its tick. At +16 ticks the
killer, at least one opponent and the round are active, with no intervening
deaths or roster change and equal counts on the two sides. Each team
gets an independent perspective at this decision. Repeated pauses allowed.
No forecast conditions on later contact, survival or round length.

Primary score is summed Brier for the next opposing gun HP contact by
+320 ticks from decision. Classes are each living friendly slot dealing
or receiving the first damage, or no unique pair (including same-tick
ambiguity and early ends). Compare new personal acoustic reports (Sound)
against current and prior movement, estimated sight, previous anonymous
reports, friendly telemetry and current pooled team reports (Team).
No hidden enemy identity, view or location enters predictors. Visibility
is a replay estimate gated by living roster, field of view, flashes,
smoke and static map. As in Dahlia, 1100-unit player_sound steps and
2000-unit weapon_fire gun reports are estimated in 8-tick bins relative
to current facing from interpolated locations. Exclude self, suppress
same-channel friendly emissions in range in the bin. Shared friendly
information is assumed. Perception, intent and causal benefit unknown.

Frozen stops at the kill on this same risk set. State updates friendly
health, equipment, spacing and actions at +16. Movement adds speed,
approach and aim. Update adds screen. Team adds pooled acoustic reports,
then Sound adds personal reports. Steps and Guns restrict this personal
addition. Peer substitutes cyclic teammates. Role keeps the killer
fixed and cycles teammates among the other roles per team, falling
back to self. Stale uses the 16 ticks ending at kill. Reverse rotates
the personal signs 180 degrees. Counts retains bins but drops direction
and interactions. Early and Recent cover ticks 1..8 and 9..16 respectively.
Personal drops fresh team counts.

Fit ridge on living player rows. Clip to [0,1], rescale if over total
mass one, assign remainder to none. Person and Direction collapse
Joint. Any is binary. Win averages friendly estimates. Breaker repeats
Joint for the unique next death if by opposing gunfire. Death simply
names the friendly casualty for any unique next death. Late and Delayed
require a second or more until the event. Clean and Clear also require
no new gun discharge anywhere before one second. Early events stay
in the denominator. Reply predicts victim slot crossed with whether
another teammate damages the same attacker before the victim dies,
afterward or neither. Require gun damage strictly later and within
128 ticks of contact or by round end. Revenge additionally requires
that attacker to kill the victim by gun and another teammate to kill
the attacker by gun strictly later within the window. Help conditions
on actual first contact. Ongoing first responders fired in the 16 ticks
through contact. Tied responders use the lowest slot.

Fixed_mass keeps Team probabilities for each direction and no event.
Allocate each direction using corresponding scores plus .005 per living
slot before normalization. Strict excludes both teams, event and map.
Teams permits shared maps. Maps excludes map only. Intervals resample
development series at fixed fits. Brier gains are reference minus model.
First alerts use first threshold per round and team role and the highest
scored class. Lead is median seconds on correct calls. Shot1 counts
hits with at least one second before the first recorded discharge by
the eventual attacker through the impact. Clean counts hits with one
second to event and no earlier discharge. First gains compare observed
to expected. Same_call compares binary Brier for identical selected
classes and clocks. All tests beyond primary are exploratory.

Paired selects nonkillers with no own shot during update and no current
potential sight. At first eligible pause per round and side, compare a
sole pulse recipient among them with a quiet peer without pulses closest
in Team involvement risk. Close requires a risk gap <=.06. Observer
also requires nearest rival ranges within 250 units. This uses spectator
data only for retrospective matching. Step excludes gun pulses. New
excludes earlier signals on the recipient. Residual subtracts expected
risk difference.

Turn uses later yaw only as outcome. Require quiet players with no
estimated sight at either landmark, one lateral quadrant and no other
channel. Compare 12..150 degree turns toward versus away measured from
decision or over the preceding quarter second. Missing and dead are
zero. Steady requires <12 degrees prior turn. Precontact gives zero
for any new gun HP by then or ambiguous first pair. Same_side and
Opposite compare the cue to the lateral bearing of live allied killer
or fallen ally's last pre-kill pose. Lead1 and Opposite columns count
subsequent first involvement at least a second ahead for those turning
toward and away. Printed slots are one-based, zero means none. 64 Hz.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm, times
from history16 import OUT, development
from peonyview16 import landmark
from rotateroute16 import bootstrap
from zephyrview16 import gaze


def cohort(d):
    initial, raw = load()
    after, valid = landmark(initial)
    live = after["live"]
    equal = live[:, :5].sum(1) == live[:, 5:].sum(1)
    same = (live == initial["live"][valid]).all(1)
    deaths = raw[raw[:, 5] == 1]
    left, right = np.searchsorted(deaths[:, 0], [after["r"], after["r"] + 1])
    unique = np.array(
        [
            ((deaths[l:h, 1] >= q - 16) & (deaths[l:h, 1] <= q)).sum() == 1
            for l, h, q in zip(left, right, after["tick"], strict=True)
        ]
    )
    ok = equal & same & unique
    now = {k: v[ok] for k, v in after.items()}
    old = {k: v[valid][ok] for k, v in initial.items()}
    times(old, raw, d)
    times(now, raw, d)
    print("eligible", np.bincount(now["live"][:, :5].sum(1)))
    return old, now, raw


def outcomes(t, raw, d):
    r = t["r"]
    n = len(r)
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    case, death, actor, victim, dead = [np.full(n, -1, int) for _ in range(5)]
    firstshot, reply, fall, revenge = [np.full(n, 999, int) for _ in range(4)]
    ties = np.zeros(n, bool)
    drops = np.full(n, -1, int)
    direct_trade = np.zeros(n, bool)
    ongoing = np.zeros(n, bool)
    responder = np.full(n, -1, int)
    clean = np.zeros(n, bool)
    any_shot = np.full(n, 999)
    for k, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, gun, kind, dmg = raw[l:h].T
        dt = tick - t["tick"][k]
        near = (dt >= 1) & (dt <= 320)
        any_shot[k] = dt[(kind == 2) & (gun == 1) & near].min(initial=999)
        casualty = near & (kind == 1)
        if casualty.any():
            death[k] = dt[casualty].min()
            lost = dst[casualty & (dt == death[k])]
            if len(lost) == 1:
                dead[k] = lost[0]
                hit = np.flatnonzero(casualty & (dt == death[k]))[0]
                if gun[hit] and src[hit] >= 0 and dead[k] >= 0 and src[hit] // 5 != dead[k] // 5:
                    drops[k] = src[hit]
                    assert t["live"][k, drops[k]]
        hp = (kind == 0) & (dmg > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        if not (near & hp).any():
            continue
        lag = dt[near & hp].min()
        pairs = np.unique(np.stack([src, dst], axis=1)[hp & (dt == lag)], axis=0)
        if len(pairs) != 1:
            ties[k] = True
            continue
        u, v = pairs[0]
        assert t["live"][k, u] and t["live"][k, v]
        actor[k], victim[k], case[k] = u, v, lag
        answer = (src >= 0) & (src // 5 == v // 5) & (src != v) & (dst == u) & (dt > lag) & (dt <= lag + 128)
        reply[k] = dt[answer & hp].min(initial=999)
        revenge[k] = dt[answer & (kind == 1) & (gun == 1)].min(initial=999)
        fall[k] = dt[(dt >= lag) & (dst == v) & (kind == 1) & (dt <= lag + 128)].min(initial=999)
        clean[k] = lag >= 64 and any_shot[k] >= 64
        if reply[k] < 999:
            rescuer = src[answer & hp & (dt == reply[k])]
            responder[k] = rescuer.min()
            ongoing[k] = np.any((src == responder[k]) & (kind == 2) & (gun == 1) & (dt <= lag) & (dt > lag - 16))
        if fall[k] < revenge[k] < 999:
            direct_trade[k] = np.any((src == u) & (dst == v) & (kind == 1) & (gun == 1) & (dt == fall[k]))
        firstshot[k] = dt[(src == u) & (kind == 2) & (gun == 1) & near & (dt <= lag)].min(initial=999)
    valid = case > 0
    early = valid & (case < 64)
    late = valid & (case >= 64)
    support = reply < fall
    after = (reply < 999) & (reply > fall)
    t.update(drops=drops, direct_trade=direct_trade, ongoing=ongoing, responder=responder)
    t.update(
        clean=clean,
        any_shot=any_shot,
        case=case,
        actor=actor,
        victim=victim,
        dead=dead,
        death=death,
        reply=reply,
        fall=fall,
        revenge=revenge,
        firstshot=firstshot,
        support=support,
        after=after,
        early=early,
        late=late,
        ties=ties,
        t_win=d.win.to_numpy()[r].astype(bool),
    )
    print(
        "contacts", valid.sum(), "ties", ties.sum(), "reply", support.sum(), after.sum(), "trades", direct_trade.sum()
    )


def candidate(t, a, i):
    x = t["x"][:, 1]
    last = t["x"][:, 0]
    row = np.arange(len(a))
    ally = np.arange(10) // 5 == i[:, None] // 5
    live = t["live"][a]
    friends = live & ally
    peers = friends & (np.arange(10) != i[:, None])
    n = friends.sum(1)
    k = x[a, i]
    prev = last[a, i]
    frame = t["geom"][a, 1]
    screen = (frame[:, :, :, 3] > 0) & ~ally[:, None, :] & friends[:, :, None]
    visible = screen[row, i]
    sees = visible.any(1)
    shots = t["own"][a, :, 1].any(2)
    steps = t["own"][a, :, 0].any(2)
    hurt = last[a, :, 5] > x[a, :, 5]
    ready = (x[a, :, 8] > 0) & (x[a, :, 9] == 0) & (x[a, :, 14] <= 0)
    lead = t["i"][a]
    cause = lead == i
    equalized = lead // 5 == i // 5
    delta = x[a, :, :3] - k[:, None, :3]
    distances = norm(delta)
    proximity = np.exp(-distances / 600)
    approach = norm(last[a, :, :3] - prev[:, None, :3]) - distances
    aim = gaze(k)
    facing = (aim[:, None] * delta).sum(2) / np.maximum(1, distances)
    speed = k[:, :3] - prev[:, :3]
    toward = (speed * aim).sum(1)
    contact = (screen & visible[:, None]).any(2)
    armed = ready[row, i]
    injury = hurt[row, i]
    fire = shots[row, i]

    def top(z):
        return (z * peers).max(1)

    def pool(z):
        return (z * peers).sum(1) / np.maximum(n - 1, 1)

    state = np.c_[
        np.ones(len(a)),
        i < 5,
        n / 4,
        n == 1,
        cause,
        equalized,
        k[:, 13],
        t["seconds"][a] / 90,
        k[:, 5] / 100,
        k[:, 6] / 100,
        k[:, 7] / 5000,
        k[:, 8].clip(0, 30) / 30,
        k[:, 9:13],
        armed,
        k[:, 14] > 0,
        injury,
        (prev[:, 5] - k[:, 5]) / 100,
        t["own"][a, i].reshape(len(a), -1),
        pool(x[a, :, 5]) / 100,
        pool(x[a, :, 7]) / 5000,
        pool(shots),
        pool(steps),
        pool(hurt),
        pool(ready),
        top(proximity),
        top(proximity * frame[row, i, :, 1]),
        top(proximity * ready),
        top(proximity * shots),
        top(proximity * hurt),
    ]
    motion = np.c_[
        norm(speed) / 60,
        toward / 60,
        (aim * gaze(prev)).sum(1),
        abs(k[:, 4]) / 45,
        top(proximity * facing),
        top(approach) / 60,
    ]
    view = np.c_[
        sees,
        visible.sum(1),
        top(contact),
        top(proximity * screen.any(2)),
        pool(screen.any(2)),
        (frame[row, i, :, 6] * visible).max(1),
        sees * armed,
        sees * injury,
        sees * fire,
    ]
    return state, motion, view, np.c_[sees, fire, injury, cause, armed]


def design(t, old, a, i):
    state, motion, view, context = candidate(t, a, i)
    past, travel, screen, before = candidate(old, a, i)
    current = t["sounds"][a, i]
    prior = old["sounds"][a, i]
    party = 2 * a + i // 5
    sizes = np.bincount(party)
    starts = np.cumsum(sizes) - sizes
    peer = starts[party] + (np.arange(len(a)) - starts[party] + 1) % sizes[party]
    assert np.all(party[peer] == party)
    hero = i == t["i"][a]
    role = np.where(hero, np.arange(len(a)), np.where(hero[peer], peer[peer], peer))
    assert np.all((party[role] == party) & (hero[role] == hero))

    def cue(z, b):
        bits = z.any(2)
        off = z[:, :, 1:].any(2)
        return np.c_[bits, off, z[:, :, 0], bits.any(1) * 1, off.any(1)[:, None] * b]

    def combined(z, b):
        return np.column_stack([cue(z[:, k], b) for k in range(2)])

    def pooled(z):
        v = np.stack([z.any(-1), z[:, :, :, 1:].any(-1)], axis=-1).reshape(len(z), -1)
        return (np.add.reduceat(v, starts, axis=0) / sizes[:, None])[party]

    blocks = dict(
        freeze=np.column_stack([past, travel, screen, combined(prior, before), pooled(prior)]),
        state=state[:, 8:],
        motion=motion,
        view=view,
        team=pooled(current),
        step=cue(current[:, 0], context),
        gun=cue(current[:, 1], context),
        peer=combined(current[peer], context),
        stale=combined(prior, context),
        role=combined(current[role], context),
        reverse=combined(np.roll(current, 2, axis=-1), context),
        early=combined(current[:, :, 1:], context),
        recent=combined(current[:, :, :1], context),
        counts=current.any(-1).reshape(len(a), -1),
    )
    t.update(
        sizes=sizes,
        party=party,
        seen=context[:, 0],
        shot=context[:, 1],
        oldseen=before[:, 0],
        pulses=current.any((2, 3)),
        prior=prior.any((1, 2, 3)),
    )
    start = 0
    ids = {}
    for k, z in blocks.items():
        ids[k] = np.arange(start, start + z.shape[1])
        start += z.shape[1]
    m = np.column_stack(list(blocks.values())).astype(float)
    update = "freeze state motion view"
    team = update + " team"
    forms = dict(
        frozen="freeze",
        state="freeze state",
        movement="freeze state motion",
        update=update,
        team=team,
        sound=team + " step gun",
        steps=team + " step",
        guns=team + " gun",
        personal=update + " step gun",
    )
    for key in ("role", "peer", "stale", "reverse", "early", "recent", "counts"):
        forms[key] = team + " " + key
    t.update(hero=hero)
    return m, {k: np.concatenate([ids[b] for b in z.split()]) for k, z in forms.items()}


def labels(t, a, i):
    strikes = t["actor"][a] == i
    receives = t["victim"][a] == i
    dead = t["dead"][a] == i
    late = t["late"][a]
    support = t["support"][a]
    answered = t["after"][a]
    broke = t["drops"][a] == i
    gun_death = dead & (t["drops"][a] >= 0)
    clear = (t["death"][a] >= 64) & (t["any_shot"][a] >= 64)
    return dict(
        clear_break=broke & clear,
        clear_loss=gun_death & clear,
        broke=broke,
        fallen=gun_death,
        delayed_break=broke & (t["death"][a] >= 64),
        delayed_loss=gun_death & (t["death"][a] >= 64),
        give=strikes,
        take=receives,
        late_give=strikes & late,
        late_take=receives & late,
        dead=dead,
        clean_give=strikes & t["clean"][a],
        clean_take=receives & t["clean"][a],
        late_dead=dead & (t["death"][a] >= 64),
        covered=receives & support,
        after=receives & answered,
        alone=receives & ~support & ~answered,
        win=t["t_win"][a] == (i < 5),
    )


def prepare():
    d = development()[0]
    old, t, raw = cohort(d)
    t["idx"] = old["idx"]
    # Friendly-only marker: live killer or victim's prior friendly pose.
    h = np.arange(len(t["i"]))
    t["live_marker"] = t["x"][h, 1, t["i"], :2]
    t["dead_marker"] = old["x"][h, 0, t["j"], :2]
    outcomes(t, raw, d)
    a, i = np.where(t["live"])
    m, f = design(t, old, a, i)
    y = labels(t, a, i)
    return d, t, a, i, m, f, y


def distributions(t, i, z):
    party = t["party"]
    n = len(t["sizes"])

    def named(items):
        v = np.zeros((n, 5 * len(items)))
        for column, key in enumerate(items):
            v[party, column * 5 + (i % 5)] = z[key]
        return v / np.maximum(1, v.sum(1))[:, None]

    pair = named(("give", "take"))
    out = dict(
        clear_break=named(("clear_break", "clear_loss")),
        breaker=named(("broke", "fallen")),
        delayed_break=named(("delayed_break", "delayed_loss")),
        joint=pair,
        person=pair[:, :5] + pair[:, 5:],
        direction=pair.reshape(n, 2, 5).sum(2),
        any=pair.sum(1, keepdims=True),
        late=named(("late_give", "late_take")),
        clean=named(("clean_give", "clean_take")),
        death=named(("dead",)),
        late_death=named(("late_dead",)),
        reply=named(("covered", "after", "alone")),
        win=(np.bincount(party, z["win"]) / t["sizes"])[:, None],
    )
    return out


def loss(q, y):
    v = q - y
    return v[:, 0] ** 2 if v.shape[1] == 1 else (v**2).sum(1) + v.sum(1) ** 2


def evaluate(d, t, i, y, p, split, rows):
    r = np.repeat(t["r"], 2)
    actual = distributions(t, i, y)
    predictions = {k: distributions(t, i, z) for k, z in p.items()}
    side = np.arange(len(r)) % 2
    winner = np.repeat(t["i"] // 5, 2) == side
    size = t["sizes"]
    groups = dict(all=r >= 0)
    if split == "strict":
        first_ids = first(t["r"], t["tick"], np.zeros(len(r) // 2), t["r"] >= 0)
        groups.update(
            equalizer=winner,
            conceding=~winner,
            first=np.isin(np.arange(len(r)) // 2, first_ids),
            large=size >= 3,
            small=size < 3,
        )
    for name, keep in groups.items():
        stats = bootstrap(d, r[keep])
        for key, target in actual.items():
            if name != "all" and key not in ("joint", "late", "death", "win"):
                continue
            if name in ("large", "small", "first") and key != "joint":
                continue
            tests = [
                ("sound", "team"),
                ("sound", "update"),
                ("sound", "peer"),
                ("sound", "role"),
                ("team", "update"),
                ("update", "frozen"),
                ("update", "movement"),
                ("movement", "state"),
            ]
            if name == "all":
                tests.extend([("sound", z) for z in ("steps", "guns", "stale", "counts", "personal")])
                if split == "strict" and key in ("joint", "late", "death"):
                    tests.extend([("sound", z) for z in ("early", "recent", "reverse")])
            for model, ref in tests:
                q = predictions[model][key][keep]
                z = target[keep]
                lhs = loss(q, z)
                rhs = loss(predictions[ref][key][keep], z)
                rows.append(
                    dict(
                        test="brier",
                        split=split,
                        scope=name,
                        label=key,
                        model=model,
                        ref=ref,
                        n=keep.sum(),
                        hits=z.sum(),
                        rate=z.sum(1).mean(),
                        pred=q.sum(1).mean(),
                        brier=lhs.mean(),
                        baseline=rhs.mean(),
                        **stats(rhs - lhs),
                    )
                )
    return actual, predictions


def alerts(d, t, actual, pred, rows):
    r = t["r"]
    n = len(r)
    tick = t["tick"]
    row = np.arange(n)
    for scope in ("equalizer", "conceding"):
        team = t["i"] // 5 if scope == "equalizer" else 1 - t["i"] // 5
        party = 2 * row + team
        for model in ("sound", "team", "update"):
            for key, cut in [
                ("delayed_break", 0.14),
                ("breaker", 0.2),
                ("clean", 0.08),
                ("joint", 0.20),
                ("joint", 0.35),
                ("person", 0.30),
                ("late", 0.14),
                ("death", 0.20),
                ("late_death", 0.14),
            ]:
                q = pred[model][key][party]
                actor = q.argmax(1)
                prob = q[row, actor]
                correct = actual[key][party][row, actor] > 0
                slots = 5 * team + actor % 5
                ids = first(r, tick, prob, prob >= cut)
                if len(ids) == 0:
                    continue
                h = ids[correct[ids]]
                delay = t["death"] if key in ("breaker", "delayed_break") or "death" in key else t["case"]
                lag = delay[h]
                shot = t["firstshot"][h]
                damage = key not in ("death", "breaker", "late_death", "delayed_break")
                taking = (t["victim"][h] == slots[h]) & damage
                rows.append(
                    dict(
                        test="first",
                        scope=scope,
                        label=key,
                        model=model,
                        n=len(ids),
                        hits=len(h),
                        rounds=len(np.unique(r)),
                        threshold=cut,
                        rate=len(h) / len(ids),
                        pred=prob[ids].mean(),
                        false=len(ids) - len(h),
                        lead=np.median(lag) / 64 if len(h) else None,
                        lead1=(lag >= 64).sum(),
                        clean=((lag >= 64) & (t["any_shot"][h] >= 64)).sum(),
                        shot1=((shot >= 64) & (shot < 999)).sum() if damage else None,
                        incoming=taking.sum() if damage else None,
                        aid=(taking & t["support"][h]).sum() if damage else None,
                        after=(taking & t["after"][h]).sum() if damage else None,
                        won=(team[h] == (~t["t_win"][h]).astype(int)).sum(),
                        **bootstrap(d, r[ids])(correct[ids] - prob[ids]),
                    )
                )
                if model == "sound" and key in ("joint", "breaker", "person", "delayed_break") and cut < 0.35:
                    for ref in ("team", "role"):
                        b = pred[ref][key][party][row, actor]
                        baseline = (correct[ids] - b[ids]) ** 2
                        mine = (correct[ids] - prob[ids]) ** 2
                        rows.append(
                            dict(
                                test="same_call",
                                scope=scope,
                                label=key,
                                model=model,
                                ref=ref,
                                n=len(ids),
                                hits=len(h),
                                threshold=cut,
                                baseline=baseline.mean(),
                                brier=mine.mean(),
                                **bootstrap(d, r[ids])(baseline - mine),
                            )
                        )
                if model == "sound" and key in ("late", "joint") and cut <= 0.2:
                    baseline = pred["team"][key][party][row, actor]
                    cue = t["sounds"][row, slots].any((2, 3))
                    select = cue.any(1) & (prob - baseline > 0.015)
                    for j in np.r_[h[(lag >= 64) & select[h]][:1], ids[~correct[ids] & select[ids]][:1]]:
                        print(
                            "case",
                            scope,
                            key,
                            r[j],
                            d.iloc[r[j]]["map"],
                            int(d.iloc[r[j]]["round"]),
                            "tick",
                            tick[j],
                            "killer",
                            t["i"][j] + 1,
                            "predict",
                            slots[j] + 1,
                            "take" if actor[j] >= 5 else "give",
                            "step,gun",
                            cue[j],
                            "q0,q",
                            round(baseline[j], 3),
                            round(prob[j], 3),
                            "pair",
                            t["actor"][j] + 1,
                            t["victim"][j] + 1,
                            "lag",
                            delay[j],
                            "shot",
                            t["firstshot"][j],
                            "twin",
                            t["t_win"][j],
                        )


def fix_mass(t, pred, key):
    # Keep the Team estimate for each direction and all no-contact mass.
    # Compare conditional allocations, with a small floor per live player.
    roster = t["live"].reshape(-1, 1, 5)
    mass = pred["team"][key].reshape(-1, 2, 5).sum(2)
    result = {}
    for name, p in pred.items():
        q = p[key].reshape(-1, 2, 5) + roster * 0.005
        q = q / q.sum(2, keepdims=True) * mass[:, :, None]
        result[name] = q.reshape(-1, 10)
    return result


def fixed(d, t, actual, pred, split, rows):
    r = np.repeat(t["r"], 2)
    stats = bootstrap(d, r)
    for key in ("joint", "late", "clean", "breaker", "delayed_break", "clear_break"):
        q = fix_mass(t, pred, key)
        for scope in ("full", "name"):

            def sum_over_direction(z, view=scope):
                return z if view == "full" else z[:, :5] + z[:, 5:]

            truth = sum_over_direction(actual[key])
            v = loss(sum_over_direction(q["sound"]), truth)
            for ref in ("team", "role", "peer", "stale", "steps", "guns", "counts"):
                if scope == "name" and ref not in ("team", "role"):
                    continue
                if split != "strict" and ref not in ("team", "role"):
                    continue
                b = loss(sum_over_direction(q[ref]), truth)
                rows.append(
                    dict(
                        test="fixed_mass",
                        split=split,
                        label=key,
                        scope=scope,
                        model="sound",
                        ref=ref,
                        n=len(r),
                        hits=truth.sum(),
                        brier=v.mean(),
                        baseline=b.mean(),
                        **stats(b - v),
                    )
                )


def matched(d, t, a, i, pred, rows):
    # One simultaneous friendly pair per side. Outcome is which player
    # participates in first cross-team gun HP, from either direction.
    group = t["party"]
    n = len(group)
    quiet = ~t["hero"] & ~t["seen"] & ~t["shot"]
    heard = t["pulses"].any(1)
    first_id = np.cumsum(t["sizes"]) - t["sizes"]
    step = t["pulses"][:, 0] & ~t["pulses"][:, 1]
    score = pred["team"]["person"][group, i % 5]
    involved = (i == t["actor"][a]) | (i == t["victim"][a])
    event = t["case"][a]
    origin = i == t["actor"][a]
    lost = i == t["dead"][a]
    x = t["x"][a, 1]
    side = i // 5
    # Optional spectator-only matching. Never an alert feature.
    opposing = (np.arange(10) // 5 != side[:, None]) & t["live"][a]
    v = x[:, :, :3] - x[np.arange(n), i, None, :3]
    dist = np.where(opposing, norm(v), np.inf)
    nearest = dist.min(1)
    for key, tag in dict(all=heard, step=step, gun=t["pulses"][:, 1], new=heard & ~t["prior"]).items():
        choose = quiet & tag
        unique = np.add.reduceat(quiet & heard, first_id) == 1
        available = np.flatnonzero(choose & unique[group])
        ids = first_id[group[available], None] + np.arange(4)
        ids = ids.clip(0, n - 1)
        valid = (group[ids] == group[available, None]) & quiet[ids] & ~heard[ids]
        gap = np.abs(score[available, None] - score[ids])
        proximity = np.abs(nearest[available, None] - nearest[ids])
        for mode, ok in [
            ("paired", valid),
            ("close", valid & (gap <= 0.06)),
            ("observer", valid & (gap <= 0.06) & (proximity <= 250)),
        ]:
            if key == "gun" and mode != "paired":
                continue
            usable = ok.any(1)
            c = available[usable]
            j = ids[np.arange(len(ids)), np.where(ok, gap, np.inf).argmin(1)][usable]
            assert np.all(group[c] == group[j])
            if not len(c):
                continue
            # Symmetric first pause per round and side (not per role).
            take = first(2 * t["r"][a[c]] + side[c], t["tick"][a[c]], np.zeros(len(c)), c >= 0)
            c, j = c[take], j[take]
            stats = bootstrap(d, t["r"][a[c]])
            for name, z in dict(
                person=involved,
                give=origin,
                take=involved & ~origin,
                late=involved & (event >= 64),
                clean=involved & t["clean"][a],
                dead=lost,
            ).items():
                if key != "all" and name in ("dead", "give", "take"):
                    continue
                if mode != "paired" and name not in ("person", "late"):
                    continue
                u = z[c].astype(float)
                w = z[j].astype(float)
                measures = dict(
                    test=mode,
                    scope=key,
                    label=name,
                    n=len(c),
                    hits=u.sum(),
                    rate=u.mean(),
                    baseline=w.mean(),
                    lead1=(involved[c] & (event[c] >= 64)).sum() if name == "person" else None,
                )
                rows.append(dict(**measures, model="observed", **stats(u - w)))
                if name == "person":
                    delta = score[c] - score[j]
                    rows.append(dict(**measures, model="residual", pred=delta.mean(), **stats(u - w - delta)))
            if mode == "close" and key == "step":
                for idx in np.r_[
                    np.where(involved[c] & t["clean"][a[c]])[0][:2], np.where(involved[j] & ~involved[c])[0][:1]
                ]:
                    b, cid, jid = a[c[idx]], c[idx], j[idx]
                    r = t["r"][b]
                    print(
                        "matched",
                        r,
                        d.iloc[r]["map"],
                        int(d.iloc[r]["round"]),
                        "tick",
                        t["tick"][b],
                        "killer",
                        t["i"][b] + 1,
                        "pick",
                        i[cid] + 1,
                        "alt",
                        i[jid] + 1,
                        "first",
                        t["actor"][b] + 1,
                        t["victim"][b] + 1,
                        "lead",
                        t["case"][b],
                        "shot",
                        t["any_shot"][b],
                        "twin",
                        t["t_win"][b],
                    )


def support(d, t, rows):
    valid = t["case"] > 0
    returned = t["reply"] < 999
    tied = returned & (t["reply"] == t["fall"])
    revenge = t["direct_trade"]
    before = t["support"]
    after = t["after"]
    alone = valid & ~returned
    assert np.all((before.astype(int) + after + tied + alone) == valid)
    r = t["r"]
    won = t["t_win"] == (t["victim"] < 5)
    for name, mask in dict(
        all=valid,
        alive=before,
        after=after,
        same_tick=tied,
        none=alone,
        ongoing=t["ongoing"],
        fresh=returned & ~t["ongoing"],
        revenge=revenge,
        no_trade_death=valid & ~revenge & (t["fall"] < 999),
        no_reply_alive=alone & (t["fall"] == 999),
    ).items():
        if not mask.any():
            continue
        delta = t["reply"][mask] - t["case"][mask]
        rows.append(
            dict(
                test="help",
                scope=name,
                label="victim",
                n=mask.sum(),
                hits=returned[mask].sum(),
                rate=returned[mask].mean(),
                aid=before[mask].sum(),
                after=after[mask].sum(),
                won=won[mask].sum(),
                reply=np.median(delta[delta < 450]) / 64 if returned[mask].any() else None,
                trade=revenge[mask].sum(),
                survived=(t["fall"][mask] == 999).sum(),
            )
        )
    for name, z in dict(alive=before, after=after).items():
        for k in np.flatnonzero(z & t["late"])[:1]:
            print(
                name,
                r[k],
                d.iloc[r[k]]["map"],
                int(d.iloc[r[k]]["round"]),
                "tick",
                t["tick"][k],
                "first",
                t["actor"][k] + 1,
                t["victim"][k] + 1,
                "damage",
                t["case"][k],
                "responder",
                t["responder"][k] + 1,
                "response",
                t["reply"][k],
                "death",
                t["fall"][k],
                "trade",
                revenge[k],
                "twin",
                t["t_win"][k],
            )


def turns(d, t, a, i, rows):
    # Outcome-only poses. Never condition the full sample on surviving.
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append((f["ix"], f["kills"], f["x"][:, [5, 7, 9]]))
    order = np.concatenate([u[0] for u in parts]).argsort()[t["idx"]]
    np.testing.assert_array_equal(
        np.concatenate([u[1] for u in parts])[order], np.c_[t["r"], t["tick"] - 16, t["i"], t["j"]]
    )
    later = np.concatenate([u[2] for u in parts])[order]
    np.testing.assert_allclose(later[:, 0], t["x"][:, 1])
    quiet = ~t["seen"] & ~t["shot"] & ~t["hero"]
    heading = t["x"][a, 1, i, 3]
    past = t["x"][a, 0, i, 3]
    before = (heading - past + 180) % 360 - 180
    marker = np.where((i // 5 == t["i"][a] // 5)[:, None], t["live_marker"][a], t["dead_marker"][a])
    gap = marker - t["x"][a, 1, i, :2]
    marker_side = (np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0])) - heading + 180) % 360 - 180
    bits = t["sounds"][a, i].any(2)
    hit = (i == t["actor"][a]) | (i == t["victim"][a])
    for channel, name in enumerate(("step", "gun")):
        active = bits[:, channel]
        # Isolate a single lateral quadrant without the other channel.
        use = quiet & (active.sum(1) == 1) & (active[:, 1] | active[:, 3]) & ~bits[:, 1 - channel].any(1)
        sign = np.where(active[:, 1], 1, -1)
        side = (np.abs(marker_side) >= 45) & (np.abs(marker_side) < 135) & (norm(gap) > 20)
        against = side & (sign * marker_side < 0)
        for scope, eligible in dict(
            all=use, steady=use & (np.abs(before) < 12), opposite=use & against, same_side=use & side & ~against
        ).items():
            mask = eligible & ~t["oldseen"]
            if mask.sum() < 10:
                continue
            stats = bootstrap(d, t["r"][a[mask]])
            for interval, k in [("prior", 0), ("quarter", 1), ("half", 2)]:
                yaw = later[a, k, i, 3]
                live = later[a, k, i, 5] > 0
                rotation = before if not k else (yaw - heading + 180) % 360 - 180
                toward = (sign * rotation >= 12) & (sign * rotation <= 150) & live & mask
                away = (sign * rotation <= -12) & (sign * rotation >= -150) & live & mask
                lead = t["late"][a] & hit
                if interval == "half":
                    no_damage = (t["case"][a] < 0) | (t["case"][a] > 32)
                    non_tie = ~t["ties"][a]
                    effect = (toward.astype(float) - away) * no_damage * non_tie
                    rows.append(
                        dict(
                            test="precontact",
                            scope=scope,
                            label=name,
                            model=interval,
                            n=mask.sum(),
                            hits=(effect > 0).sum(),
                            rate=(effect[mask] > 0).mean(),
                            baseline=(effect[mask] < 0).mean(),
                            **stats(effect[mask]),
                        )
                    )
                rows.append(
                    dict(
                        test="turn",
                        scope=scope,
                        label=name,
                        model=interval,
                        n=mask.sum(),
                        hits=toward.sum(),
                        rate=toward.sum() / mask.sum(),
                        baseline=away.sum() / mask.sum(),
                        survivors=(live & mask).sum(),
                        lead1=(lead & toward).sum(),
                        opposite=(lead & away).sum(),
                        **stats((toward.astype(float) - away)[mask]),
                    )
                )


def main():
    d, t, a, i, m, f, y = prepare()
    rows = []
    for split, p in forecast(d, dict(r=t["r"][a]), m, f, y):
        actual, pred = evaluate(d, t, i, y, p, split, rows)
        fixed(d, t, actual, pred, split, rows)
        if split == "strict":
            turns(d, t, a, i, rows)
            support(d, t, rows)
            matched(d, t, a, i, pred, rows)
            alerts(d, t, actual, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "rubyview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

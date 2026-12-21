"""After turning toward a hidden gunner, who hits whom next?

One actor and clock per prismcue16 setup. A starts aligned. B is
the nearest previously hidden, separated live opponent who fired in
the 32 ticks ending at setup, not necessarily the nearest hidden
opponent. Require A, B and actor alive half a second later. That later
tick is the prediction cutoff. Every live opponent competes for the
first exchange with the actor over the next 128 ticks. Both directions
and no unique contact are distinct. Ambiguous first ticks and rounds
ending before contact go to no unique contact. The event concerns
positive firearm HP damage. No kills or round wins are inferred.

Switched means within 20 horizontal degrees of the gunner's initial
bearing and closer to it than A's at the cutoff. Hidden means neither
actor nor B has potential sight of the other at that sample. Clearance
combines static map rays, smoke, flash and view estimates. The setup
requires B absent only from the actor's potential sight. No hearing,
awareness or intentions are observed. Historical samples can favor
rounds continuing to the next regular pause. Anchor uses only forecasts
made at the pause. First takes the earliest eligible actor per round,
with player slot resolving a simultaneous choice.

Counts: gunner_deal and original_deal mean the focal actor deals the
first damage to B or A respectively, take means they receive it.
Probabilities in counts use the both model. Neither is a turn ending
on neither A nor B. Clean_turn also requires stable actor HP and
no actor shots from setup through cutoff. New_a and new_b require an
originally blocked line at cutoff, while opening_a and opening_b can
include lines already clear. A projected line is any clear eye/chest
ray at 250, 500 or 1000 ms moving either or both endpoints along their
last 250 ms horizontal velocity, stopping at static obstacles. It does
not project view, smoke, flash, fights or a legal route. Lateral uses
fixed sideways options. Both combines these with forward movement.

A contact model, conditional opposing-player rank and conditional side
give eleven mutually exclusive probabilities. All cue comparisons
share contact probability. Projected geometry modifies all three stages.
History includes prior aim and sight, actual adds source and response
terms. Complete adds these terms to forward. Joint and gunner scores
keep no-contact cases. Identity and direction are conditional on a
unique first exchange. Versus_gunner also requires B to be first.
Development splits exclude both teams, map and tournament together.
Gain is reference minus candidate Brier. Pointwise series bootstrap
intervals hold forecasts fixed, across exploratory comparisons.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from focalcue16 import events
from history16 import OUT, development
from prismcue16 import candidates, dot, face, lock, norm, unit
from rotateroute16 import bootstrap


def cohort(d, h, seen):
    r, k, i, a, _, _ = candidates(h, seen)
    actor = h[r, k, i]
    order = (1 - i[:, None] // 5) * 5 + np.arange(5)
    others = h[r[:, None], k[:, None], order]
    dist = norm(others[:, :, :3] - actor[:, None, :3])
    bearing = unit(others[:, :, :2] - actor[:, None, :2])
    sep = unit(h[r, k, a, :2] - actor[:, :2])
    allowed = (others[:, :, 5] > 0) & ~seen[r[:, None], k[:, None], i[:, None], order] & (dist <= 1600)
    allowed &= (dot(bearing, face(actor)[:, None]) <= np.cos(np.deg2rad(25))) & (
        dot(bearing, sep[:, None]) <= np.cos(np.deg2rad(30))
    )
    row, slot = np.where(allowed)
    timing = events(d, r[row], k[row], i[row], order[row, slot])
    gun = np.zeros_like(allowed)
    gun[row, slot] = timing["guns"](order[row, slot], 0) > 0
    b = order[:, 0] + np.where(gun, dist, np.inf).argmin(1)
    live = h[r, k + 1, :, 5] > 0
    n = np.arange(len(i))
    take = gun.any(1) & live[n, i] & live[n, a] & live[n, b]
    return r[take], k[take], i[take], a[take], b[take], order[take], gun[take]


def build(d, h):
    h = h[:, -9:]
    past = dict(np.load(OUT / "pastview-local.npz"))
    seen = past["possible"]
    r, k, i, a, b, enemy, gun = cohort(d, h, seen)
    now = k + 1
    u = np.arange(len(r))
    A = a % 5
    B = b % 5
    old = h[r, k, i]
    actor = h[r, now, i]
    way_a = unit(h[r, k, a, :2] - old[:, :2])
    way_b = unit(h[r, k, b, :2] - old[:, :2])

    def turn(f):
        return (dot(f, way_b) >= np.cos(np.deg2rad(20))) & (dot(f, way_b) > dot(f, way_a))

    changed = turn(face(actor))
    valid = h[r[:, None], now[:, None], enemy, 5] > 0
    timing = events(d, np.repeat(r, 5), np.repeat(now, 5), np.repeat(i, 5), enemy.ravel())
    lag = timing["lag"].reshape(-1, 5)
    first = lag.min(1)
    ties = (first <= 128) & (((lag == first[:, None]).sum(1) > 1) | timing["tie"].reshape(-1, 5)[u, lag.argmin(1)])
    contact = (first <= 128) & ~ties
    target = contact[:, None] & (lag == first[:, None])
    assert not (target & ~valid).any()
    own = target & timing["side"].reshape(-1, 5)
    victim = target & ~own
    prior = timing["prior"].reshape(-1, 5)
    shooter = timing["guns"](enemy.ravel(), 0).reshape(-1, 5)
    personal = timing["guns"](np.repeat(i, 5), 0).reshape(-1, 5)
    discharge = timing["guns"](enemy.ravel(), 32).reshape(-1, 5)
    assert (discharge[u, B] > 0).all()
    older = timing["guns"](enemy.ravel(), 64).reshape(-1, 5)
    other_contacts = timing["contacts"](enemy.ravel(), np.repeat(i, 5), 0).reshape(-1, 5, 2)
    hidden = ~seen[r, now, i, b] & ~seen[r, now, b, i]
    hold = (dot(face(actor), way_a) >= np.cos(np.deg2rad(20))) & (dot(face(actor), way_a) >= dot(face(actor), way_b))
    clear = (actor[:, 5] == old[:, 5]) & (personal[:, 0] == 0)
    return dict(
        r=r,
        k=k,
        i=i,
        a=a,
        b=b,
        A=A,
        B=B,
        now=now,
        old=old,
        actor=actor,
        gun=gun,
        enemy=enemy,
        changed=changed,
        hidden=hidden,
        hold=hold,
        clear=clear,
        valid=valid,
        contact=contact,
        target=target,
        own=own,
        victim=victim,
        ties=ties,
        first=first,
        prior=prior,
        shooter=shooter,
        personal=personal,
        discharge=discharge,
        older=older,
        other_contacts=other_contacts,
    ), past


def project(d, h, t):
    # Omit duplicate clocks from raycasting only; the task remains
    # one forecast per actor. Grid uses 250 ms motion ending at cutoff.
    from gapcorner16 import paths

    r, n = t["r"], t["now"]
    _, pick, rows = np.unique(9 * r + n, return_index=True, return_inverse=True)
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    frame = 4 * (n[pick] - 4)
    now = h[r[pick], n[pick]]
    previous = poses[r[pick], frame - 2]
    np.testing.assert_allclose(poses[r[pick], frame, :, :3], now[:, :, :3], atol=0.01)
    e, i, j, raw = paths(d.iloc[r[pick]].reset_index(drop=True), now, previous)
    packed = np.zeros((len(pick), 10, 10, 5, 3, 3), bool)
    packed[e, i, j] = raw
    q = rows[:, None]
    a = t["i"][:, None]
    b = t["enemy"]
    outgoing = packed[q, a, b]
    incoming = packed[q, b, a][..., [1, 0, 2]]
    return outgoing, incoming


def design(data, h, t, past):
    from gapfresh16 import rotate

    h = h[:, -9:]
    r, i, k, n, enemy, live = [t[key] for key in ("r", "i", "k", "now", "enemy", "valid")]
    q = np.arange(len(r))[:, None]
    slots = np.arange(5)
    A = slots == t["A"][:, None]
    B = slots == t["B"][:, None]
    equipment = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    seen = past["possible"]

    def block(*parts):
        return np.stack(np.broadcast_arrays(live, *parts)[1:], axis=2).astype(float)

    def join(*parts):
        return np.concatenate(parts, axis=2)

    me = i[:, None]
    u = r[:, None]
    now = n[:, None]
    then = k[:, None]
    x = h[u, now, me]
    y = h[u, now, enemy]
    before = h[u, then, me]
    was = h[u, then, enemy]
    d = y[:, :, :3] - x[:, :, :3]
    near = np.exp(-norm(d) / 750)
    axis = unit(d[:, :, :2])
    gap = unit(was[:, :, :2] - before[:, :, :2])

    def weapon(j):
        w, clip, reload = equipment[u, now - 4, j].transpose(2, 0, 1)
        return ((w >= 4) & (clip > 0) & (reload == 0)).astype(float)

    def gaze(a, b):
        yaw, pitch = np.deg2rad(a[..., 3]), np.deg2rad(a[..., 4])
        heading = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        path = b[:, :, :3] - a[:, :, :3]
        path[:, :, 2] += -19 + 18 * a[:, :, 11] - 14 * b[:, :, 11]
        deg = np.rad2deg(np.arccos(dot(heading, unit(path)).clip(-1, 1)))
        return np.exp(-deg / 20), np.exp(-deg / 5)

    mine, precise = gaze(x, y)
    theirs, pinned = gaze(y, x)
    view = seen[u, now, me, enemy].astype(float)
    back = seen[u, now, enemy, me].astype(float)
    ready = weapon(me)
    loaded = weapon(enemy)
    move = (x[:, :, :2] - before[:, :, :2]) / 125
    travel = (y[:, :, :2] - was[:, :, :2]) / 125
    approach = dot(move, axis)
    advance = dot(travel, -axis)
    shot = t["shooter"] > 0
    own_shot = t["personal"] > 0
    prior = t["prior"] < 32
    base = block(
        near,
        near * near,
        mine,
        theirs,
        precise,
        pinned,
        mine * theirs,
        mine * near,
        theirs * near,
        view,
        back,
        mine * view,
        theirs * back,
        view * ready,
        back * loaded,
        rays[u, now, me, enemy].mean(2),
        past["smoke"][u, now, me, enemy],
        approach,
        advance,
        norm(travel),
        mine * approach,
        theirs * advance,
        near * (approach + advance),
        shot,
        shot * theirs,
        prior,
        loaded,
        y[:, :, 5] / 100,
        y[:, :, 7] / 5000,
        *t["other_contacts"].transpose(2, 0, 1),
    )
    # Direction features encode the actor minus this opponent.
    duel = block(
        i[:, None] // 5,
        mine - theirs,
        precise - pinned,
        view - back,
        ready - loaded,
        view * ready - back * loaded,
        mine * ready - theirs * loaded,
        (mine - theirs) * near,
        approach - advance,
        norm(move) - norm(travel),
        own_shot.astype(float) - shot,
        (x[:, :, 5] - y[:, :, 5]) / 100,
        (x[:, :, 7] - y[:, :, 7]) / 5000,
        (past["flash"][u, now, me] > 0).astype(float) - (past["flash"][u, now, enemy] > 0),
        *t["other_contacts"].transpose(2, 0, 1),
    )
    old_align = dot(face(before), gap)
    now_align = dot(face(x), gap)
    origin = lock(old_align)
    history = block(A, origin, dot(face(was), -gap), seen[u, then, me, enemy], seen[u, then, enemy, me])
    angle_fits = join(base, 0.4 * history)
    direction = join(duel, 0.4 * history)
    # Cue tests share the same contact mass. Use no previous source
    # identity in the hazard, only the strongest current opportunities.
    hazard = np.c_[
        live.sum(1), norm(move), ready, own_shot[:, 0], (base * live[:, :, None]).max(1), (base[:, :, 0] * live).sum(1)
    ]
    # Preserve the marked emitter, replacing only the rotation in
    # the movement control. Other controls reassign or time-shift fire.
    peer = rotate(h[r, n, :, 5] > 0)
    peer_slot = peer[q, enemy] % 5
    shifted = t["discharge"][q, peer_slot]
    possible = (
        (~A)
        & live
        & (~seen[u, then, me, enemy])
        & (old_align <= np.cos(np.deg2rad(25)))
        & (dot(gap, gap[q, t["A"][:, None]]) <= np.cos(np.deg2rad(30)))
        & (norm(was[:, :, :3] - before[:, :, :3]) <= 1600)
    )
    assert ((possible & (t["discharge"] > 0)) == (live & t["gun"])).all()

    def marked(count):
        active = possible & (count > 0)
        closest = np.where(active, norm(was[:, :, :3] - before[:, :, :3]), np.inf).argmin(1)
        return active & (slots == closest[:, None])

    def activity(count):
        return block(count > 0, count.clip(max=4) / 4, marked(count))

    np.testing.assert_array_equal(marked(t["discharge"]), B)

    def reaction(start, end, count):
        turn = dot(end - start, gap)
        cos = dot(end, gap)
        locked = lock(cos)
        change = (cos >= np.cos(np.deg2rad(20))) & (cos > cos[q, t["A"][:, None]])
        assignment = marked(count)
        specific = assignment & change
        return block(
            turn,
            locked,
            change,
            turn * assignment,
            locked * assignment,
            specific,
            A * specific.any(1)[:, None],
            (count > 0) * turn,
        )

    alt = peer[q, me]
    pre = face(h[u, then, alt])
    post = face(h[u, now, alt])
    sine = pre[:, :, 0] * post[:, :, 1] - pre[:, :, 1] * post[:, :, 0]
    fake = (
        face(before) * dot(pre, post)[:, :, None]
        + np.stack([-face(before)[:, :, 1], face(before)[:, :, 0]], 2) * sine[:, :, None]
    )
    np.testing.assert_array_equal(
        (B & ((now_align >= np.cos(np.deg2rad(20))) & (now_align > now_align[q, t["A"][:, None]]))).any(1), t["changed"]
    )
    t["swap"] = alt[:, 0] != i
    t["alternate"] = (possible & ~B).any(1)
    earlier = face(h[u, then - 1, me])
    gun = t["discharge"]
    extra = dict(
        source=activity(gun),
        motion=reaction(face(before), face(x), gun)[:, :, :3],
        actual=join(activity(gun), reaction(face(before), face(x), gun)),
        lag=join(activity(t["older"]), reaction(face(before), face(x), t["older"])),
        wrong=join(activity(shifted), reaction(face(before), face(x), shifted)),
        previous=join(activity(gun), reaction(earlier, face(before), gun)),
        peer=join(activity(gun), reaction(face(before), fake, gun)),
    )
    forms = dict(state=(base, duel), history=(angle_fits, direction))
    for name, v in extra.items():
        forms[name] = (join(angle_fits, 0.4 * v), join(direction, 0.4 * v))
    p, z = project(data, h, t)
    hazards = {"base": hazard}
    for name, sel in [("forward", [0]), ("reverse", [1]), ("substitute", [2]), ("lateral", [3, 4])]:
        out = p[:, :, sel].any(2)
        inc = z[:, :, sel].any(2)
        line = out | inc
        opening = line.any((2, 3)).astype(float)
        combined = line[:, :, :, 2].mean(2)
        actor_moves = line[:, :, :, 0].mean(2)
        enemy_moves = line[:, :, :, 1].mean(2)
        attack = out.mean((2, 3))
        threat = inc.mean((2, 3))
        both = mine + theirs
        feats = block(
            opening,
            combined,
            actor_moves,
            enemy_moves,
            opening * near,
            combined * near,
            combined * both,
            attack * mine,
            threat * theirs,
        )
        bias = block(actor_moves - enemy_moves, attack - threat, attack * mine - threat * theirs)
        forms[name] = join(angle_fits, feats), join(direction, bias)
        hazards[name] = np.c_[hazard, feats.max(1), combined.sum(1)]
        if name == "forward":
            t["possible"] = opening.astype(bool)
            forms["complete"] = join(forms["actual"][0], feats), join(forms["actual"][1], bias)
    t["blocked"] = ~(rays[u, now, me, enemy] | rays[u, now, enemy, me]).any(2)
    for key, name in (("forward", "both"), ("reverse", "back_side"), ("substitute", "swap_side")):
        forms[name] = tuple(
            join(forms[key][side], forms["lateral"][side][:, :, base_width:])
            for side, base_width in enumerate([angle_fits.shape[2], direction.shape[2]])
        )
        hazards[name] = np.c_[hazards[key], hazards["lateral"][:, hazard.shape[1] :]]
    return forms, hazards


def forecast(d, t, forms, hazard):
    from concurrent.futures import ThreadPoolExecutor

    from commitjoint16 import fitlog
    from scipy.special import expit, softmax
    from triggercue16 import refit

    r = t["r"]
    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(test.astype(int) for _, test in folds), np.ones(len(r)))
    engaged = t["contact"]
    target, live = t["target"], t["valid"]
    masses = {}
    for key, pool in hazard.items():
        mass = np.zeros(len(r))
        for train, test in folds:
            m = fitlog(pool[train], engaged[train], 0.2)
            mass[test] = m.predict_proba(pool[test])[:, 1]
        masses[key] = mass

    def train_name(name):
        x, side = forms[name]
        rank = np.zeros(target.shape)
        direction = np.zeros(target.shape)
        for train, test in folds:
            a = train & engaged
            coef = refit(x[a], live[a], target[a].astype(float))
            rank[test] = softmax(np.where(live[test], x[test] @ coef, -np.inf), axis=1)
            fit = target & train[:, None]
            model = fitlog(side[fit], t["own"][fit], 0.10)
            direction[test] = expit(side[test] @ model.coef_[0] + model.intercept_[0])
        mass = masses.get("forward" if name == "complete" else name, masses["base"])
        p = rank * mass[:, None]
        out = np.c_[p * direction, p * (1 - direction), 1 - mass]
        np.testing.assert_allclose(out.sum(1), 1)
        print(name, ((rank[engaged] - target[engaged]) ** 2).sum(1).mean(), flush=True)
        return out, rank, direction

    with ThreadPoolExecutor(2) as workers:
        return dict(zip(forms, workers.map(train_name, forms)))


def audit(t):
    q = t["k"] == 7
    r, i, enemy = t["r"][q], t["i"][q], t["enemy"][q]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    fi = np.load(OUT / "fireclock-local.npz")["counts"]
    np.testing.assert_array_equal(t["discharge"][q], fi[r[:, None], -2, enemy])
    np.testing.assert_array_equal(t["shooter"][q], fi[r[:, None], -1, enemy])
    x = gun[r[:, None], i[:, None], enemy]
    y = gun[r[:, None], enemy, i[:, None]]
    combined = np.c_[x, y]
    lag = np.where(combined > 0, combined, 999)
    early = (lag == lag.min(1, keepdims=True)) & (lag <= 128)
    first = early & (early.sum(1, keepdims=True) == 1)
    np.testing.assert_array_equal(np.c_[t["own"], t["victim"]][q], first)


def evaluate(d, t, pred):
    r = t["r"]
    n = np.arange(len(r))
    truth = np.c_[t["own"], t["victim"], ~t["contact"]]
    a, b = t["A"], t["B"]
    key = t["target"].argmax(1)
    hit = t["contact"]
    actor = t["own"].any(1)
    b_hit = t["target"][n, b]
    direction = actor.astype(float)
    changed = t["changed"]
    hidden = t["hidden"]
    round_id = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    order = np.lexsort((t["i"], t["k"], d.seconds.to_numpy()[r]))
    choose = order[np.unique(round_id[order], return_index=True)[1]]
    masks = dict(
        all=r >= 0,
        anchor=t["k"] == 7,
        first=np.isin(n, choose),
        alternative=t["alternate"],
        moved=changed,
        held=t["hold"],
        neither=~changed & ~t["hold"],
        fresh=t["older"][n, b] == 0,
        hidden=hidden,
        hidden_turn=hidden & changed,
        clean_turn=hidden & changed & t["clear"],
        hidden_hold=hidden & t["hold"],
        hidden_other=hidden & ~changed & ~t["hold"],
        opening_b=changed & hidden & t["possible"][n, b],
        closed_b=changed & hidden & ~t["possible"][n, b],
        opening_a=changed & hidden & t["possible"][n, a],
        closed_a=changed & hidden & ~t["possible"][n, a],
        new_b=changed & t["blocked"][n, b] & t["possible"][n, b],
        still_b=changed & t["blocked"][n, b] & ~t["possible"][n, b],
        new_a=changed & hidden & t["blocked"][n, a] & t["possible"][n, a],
        still_a=changed & hidden & t["blocked"][n, a] & ~t["possible"][n, a],
        aim_risk=changed & hidden & ~t["possible"][n, b] & t["possible"][n, a],
        chase=changed & hidden & t["possible"][n, b] & ~t["possible"][n, a],
        both_blocked=changed & t["blocked"][n, b] & t["blocked"][n, a],
        lagged_turn=changed & hidden & (t["older"][n, b] > 0),
    )
    tests = [
        ("history", "state"),
        ("source", "history"),
        ("actual", "state"),
        ("actual", "history"),
        ("actual", "source"),
        ("actual", "motion"),
        ("actual", "lag"),
        ("actual", "wrong"),
        ("actual", "previous"),
        ("actual", "peer"),
        ("forward", "history"),
        ("forward", "reverse"),
        ("forward", "substitute"),
        ("forward", "lateral"),
        ("complete", "forward"),
        ("both", "history"),
        ("both", "forward"),
        ("both", "lateral"),
        ("both", "back_side"),
        ("both", "swap_side"),
    ]
    loss = {}
    for name, (p, rank, who) in pred.items():
        specific = p[n, b] + p[n, b + 5]
        loss[name] = dict(
            joint=((p - truth) ** 2).sum(1),
            occurrence=(1 - p[:, -1] - hit) ** 2,
            gunner=(specific - b_hit) ** 2,
            identity=((rank - t["target"]) ** 2).sum(1),
            direction=(who[n, key] - direction) ** 2,
            versus_gunner=(who[n, b] - direction) ** 2,
        )
    rows = []
    for scope, sel in masks.items():
        # Record all outcome counts, including competing actors and no contact.
        probs = pred["both"][0]
        row = dict(
            scope=scope,
            task="counts",
            n=sel.sum(),
            windows=len(np.unique(r[sel])),
            gunner_deal=t["own"][sel, b[sel]].sum(),
            gunner_take=t["victim"][sel, b[sel]].sum(),
            original_deal=t["own"][sel, a[sel]].sum(),
            original_take=t["victim"][sel, a[sel]].sum(),
            other=(hit & ~b_hit & ~t["target"][n, a] & sel).sum(),
            none=(~hit & sel).sum(),
            ties=t["ties"][sel].sum(),
            p_deal=probs[sel, b[sel]].mean(),
            p_take=probs[sel, b[sel] + 5].mean(),
            p_original_deal=probs[sel, a[sel]].mean(),
            p_original_take=probs[sel, a[sel] + 5].mean(),
            slow_gunner=(sel & b_hit & (t["first"] >= 64)).sum(),
        )
        rows.append(row)
        for task, eligible in dict(
            joint=sel, occurrence=sel, gunner=sel, identity=sel & hit, direction=sel & hit, versus_gunner=sel & b_hit
        ).items():
            if eligible.sum() < 40:
                continue
            compare = bootstrap(d, r[eligible])
            for model, ref in tests:
                if scope not in ("all", "hidden_turn") and not (
                    scope in ("anchor", "first", "clean_turn", "both_blocked", "alternative")
                    and task in ("joint", "identity", "direction")
                    and ref in ("history", "forward", "lateral", "reverse", "substitute", "wrong", "swap_side")
                ):
                    continue
                p = loss[model][task][eligible]
                q = loss[ref][task][eligible]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        n=len(p),
                        model=model,
                        ref=ref,
                        brier=p.mean(),
                        baseline=q.mean(),
                        **compare(q - p),
                    )
                )
    return pd.DataFrame(rows)


def main():
    d, h = development()[:2]
    t, past = build(d, h)
    audit(t)
    forms, hazard = design(d, h, t, past)
    pred = forecast(d, t, forms, hazard)
    evaluate(d, t, pred).to_csv(OUT / "latticecue.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()

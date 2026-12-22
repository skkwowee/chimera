"""Zoisite. A rapid burst pauses. Who takes the next exchange?

Spectator diagnostics on development only. Start from fresh opposing
preplant firearm wounds in Refuge, lethal or otherwise. Require a gun
discharge by that attacker at the wound. Look every eight ticks from
+16 through +64. At the PREVIOUS sample, eight ticks before the read,
their last two shots were 4..8 ticks apart. Project that same interval
once. Only keep clocks where it would fall in the eight ticks through
the read. Require a live attacker, another living opponent besides the
original target, preplant and active at the read. Retain the most recent
qualifying wound if shooter and clock coincide. Multiple reads may share
a fight. Stop means no attacker discharge during those eight ticks.
This includes interruptions for any reason. No later-event filtering.

Primary set before scoring. On strict held clocks, does Break improve
summed five-way Brier over State for the next opposing firearm damage
involving this shooter over +1..64 after the read? Same attack, same
return, attack on a different player, damage by a different player
(Cover), or none. Distinct simultaneous directed pairs count as none.
The initial pair need not remain intact. Early endings remain in the
denominator. Break adds only the one stop indicator. State includes
the prior rhythm, recent health and movement, present ammo and reload,
flash, team resources, original-pair static rays plus pose and spacing
of surviving helpers. It never sees previous ammunition or the shooter's
discharge count during the update. These are spectator forecasts and
the inputs can indirectly reveal a shot. Controls include a meter for
the last shot's timing, a pause by a different player and old activity.
Positive score gains reduce Brier. Series intervals resample predictions,
without retraining. Maps, teams and strict team+event+map refits overlap.
Both external reserves stay closed.

Turn tests a shooter yaw departure of >=25 degrees from the read through
+48. Acquire is at least one quiet opponent of this shooter turning
>=20 degrees toward the shooter's frozen bearing, from over 30 degrees
off to <=20, by +48. Exclude the initial victim. Quiet means no personal
gunfire over the 16 ticks ending at the read. Sample poses at +16..48
on a 16-tick lattice anchored to injury. Alive at measurement required
for a turn label. No sight claim or observed reaction to an absence.
Shoot records at least one such quiet helper firing over +1..48.
Retaliate is a Cover by a helper quiet at the read. Danger is any
opposing firearm HP on the attacker through +64. Lost and Won are
attacker death through +64 and attacker's side win. Late_cover requires
>=32 ticks lead to the first Cover and no earlier shot from that helper
during +1..31. Restart is any attacker shot by +16. Silent requires no
attacker discharge through +64 including deaths and early endings.
Reloading is an observed state, never inferred from an empty clip.
Exploratory pulse and phase tests added after checking Break.
Count knows interruption, shot count and interruption interactions.
Projected assumes the last discharge in the update was on the prior
beat whenever any shot was recorded. Pulse uses its exact timing and
models interactions of expected cooldown and aim. Delay substitutes an
eight-tick observation ending four ticks early for the shooter's most
recent eight ticks, retaining the same current state. All use the same
actual decision time. Estimated tempo ignores gun switches, burst modes
and subtick mechanics. A 64 Hz tick is 15.625 ms. Quick outcomes look
ahead one to four ticks. None of these constitute a live response cue.
Proxy is synthetic. For the nearest quiet other opponent (nearest
other if none quiet), anchor to the shooter's bearing eight ticks ago
when within 2,000 units. Estimate silence through the read in a
30-degree half-sector about it, suppressing ticks with another nearby
friendly shot. Plain keeps such ticks, Coarse masks the whole update,
Shifted offsets the sector by 90 degrees. These are spectator probes
of loss of information and falsely apparent interruptions. Heard
uses the actual tick pattern of those same synthetic sector reports.
Across measures the same way using a 90-degree offset. The silent
sector flag requires being in range initially. Out of range, Heard
and Across use zero reported activity with an explicit range flag.
Delayed16 and Delayed32 score the same five states with a minimum lead
of 16 or 32 ticks. Earlier damage maps to the null class rather than
selecting the risk set. Fight rows show event counts and predictions
for Cover only alongside the five-state sum of Brier losses. Load is
a sampled transition to a live reloading state from non-reload on the
same future pose schedule as Turn. Switches and exits remain possible.
Examples use one-based slots. Repeated held prompts and descriptive
comparisons cannot establish deliberate timing, player audio or cause.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from epidotecue16 import angle, norm
from exactbridge16 import partners
from garnetcue16 import stats
from history16 import OUT, development
from labradoritecue16 import wrap
from onyxcue16 import alerts
from peonycue16 import slot
from refugegrid16 import read
from refugeline16 import lines
from varisciteview16 import ridge

SLOTS = np.arange(10)
ANCHOR = 32


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        assert len(f["done"]) == 83
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    count = hi - lo
    u = np.repeat(np.arange(len(lo)), count)
    q = np.arange(len(u)) + (lo - count.cumsum() + count)[u]
    dt = raw[q, 1] - z["tick"][u]
    ok = (dt >= -ANCHOR) & (dt <= 128)
    u, dt = u[ok], dt[ok]
    src, dst, gun, kind, hp = raw[q[ok], 2:].T
    n = len(lo)
    k = z["i"][u]
    f = (src >= 0) & (gun == 1) & (kind == 2)
    fire = np.zeros((n, ANCHOR + 129, 10), bool)
    fire[u[f], ANCHOR + dt[f], src[f]] = True
    hp = (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    hp &= (src == k) | (dst == k)
    # Bit per direction and opponent, no artificial tie-breaking.
    other = np.where(src == k, dst, src)
    code = other + 10 * (dst == k)
    hits = np.zeros((n, ANCHOR + 129), np.int32)
    np.bitwise_or.at(hits, (u[hp], ANCHOR + dt[hp]), 1 << code[hp])
    death = np.full(n, 999)
    dead = (kind == 1) & (dst == k) & (dt >= 0)
    np.minimum.at(death, u[dead], dt[dead])
    return fire, hits, death


def opportunities(z, fire, death):
    rows = []
    j = np.arange(len(death))
    src = z["i"]
    personal = fire[j, :, src]
    for age in range(16, 65, 8):
        # Prefix ends eight ticks before scoring. No dependence on
        # interruption, death or subsequent event in defining rhythm.
        old = np.arange(-ANCHOR, age - 7)
        t0, t1, t2 = np.sort(np.where(personal[:, : len(old)], old, -99), axis=1)[:, -3:].T
        gap = t2 - t1
        due = t2 + gap
        phase = (gap >= 4) & (gap <= 8) & (t2 >= 0) & (due > age - 8) & (due <= age)
        pos = z["x"][:, z["off"].searchsorted(age)]
        opp = (src[:, None] // 5 != SLOTS // 5) & (z["j"][:, None] != SLOTS)
        still = (z["remaining"] > age) & (z["tick"] + age < z["plant"])
        live = (pos[j, src, 5] > 0) & (death > age) & ((pos[..., 5] > 0) & opp).any(1)
        valid = phase & personal[:, ANCHOR] & still & live
        rows.append(np.c_[j, age * np.ones(len(j), int), gap, age - due, t2, t1, t0][valid])
    data = np.concatenate(rows)
    u, age = data[:, :2].T
    _, take = np.unique(np.c_[z["r"][u], z["tick"][u] + age, z["i"][u]], axis=0, return_index=True)
    u, age, gap, over, last, prev, prior = data[take].T
    print("raw", len(data), "unique", len(take), flush=True)
    return dict(u=u, age=age, gap=gap, over=over, last=last, prev=prev, prior=prior)


def window(sig, u, age, left, right):
    return sig[u[:, None], age[:, None] + ANCHOR + np.arange(left, right + 1)]


def assemble():
    d = development()[0]
    z = read()
    line = lines()
    np.testing.assert_array_equal(z["tick"], line["tick"])
    np.testing.assert_array_equal(z["r"], line["r"])
    fire, hp, death = events(z)
    t = opportunities(z, fire, death)
    u, age = t["u"], t["age"]
    h = z["off"].searchsorted(age)
    np.testing.assert_array_equal(z["off"][h], age)
    i = z["i"][u]
    j = z["j"][u]
    r = z["r"][u]
    cur = z["x"][u, h]
    last = z["x"][u, h - 1]
    prev = z["x"][u, h - 2]
    q = np.arange(len(u))
    live = cur[:, :, 5] > 0
    helper = (i[:, None] // 5 != SLOTS // 5) & (j[:, None] != SLOTS) & live
    now = window(fire, u, age, -7, 0)
    recent = window(fire, u, age, -15, 0)
    quiet = helper & ~recent.any(1)
    stopped = ~now[q, :, i].any(1)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = d.iloc[r[ix]]["map"].to_numpy()
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != k, arena == k) for k in np.unique(arena)],
    )
    for groups in folds.values():
        assert (np.stack([test for train, test in groups]).sum(0) == 1).all()
    t.update(
        cur=cur,
        last_pose=last,
        prev_pose=prev,
        helper=helper,
        live=live,
        quiet=quiet,
        stop=stopped,
        q=q,
        i=i,
        j=j,
        r=r,
        h=h,
        group=group,
        folds=folds,
        tick=z["tick"][u] + age,
        wound=z["tick"][u],
        frame=d.iloc[r].reset_index(drop=True),
        clock=(z["tick"][u] + age - z["start"][u]) / 64,
        harm=z["dmg"][u],
        win=d.win.to_numpy(bool)[r] == (i < 5),
        recent=recent,
        shot=now[q, :, i],
        forward=line["forward"][u, h],
        back=line["back"][u, h],
        prior_ray=line["forward"][u, h - 1],
        prior_back=line["back"][u, h - 1],
        hp=window(hp, u, age, -15, 0),
        old=window(fire, u, age, -23, -16),
    )
    return t, labels(t, z, fire, hp, death)


def labels(t, z, fire, hp, death):
    u, age, i, j, q = [t[k] for k in ["u", "age", "i", "j", "q"]]
    future = window(hp, u, age, 1, 64)
    dt = np.argmax(future != 0, axis=1)
    code = future[q, dt]
    single = (code > 0) & ((code & (code - 1)) == 0)
    who = np.log2(code.clip(min=1)).astype(int)
    target = who % 10
    incoming = who >= 10
    other = target != j
    aim = (other * 2 + incoming).astype(int)
    category = np.where(single, aim, 4)
    events = window(fire, u, age, 1, 64)

    def first(m):
        return np.where(m.any(1), m.argmax(1) + 1, 999)

    next_shot = first(events[q, :, i])
    theirs = first(events[q, :, target])
    ally = t["quiet"][q, target]
    target_soon = (category == 3) & (theirs <= dt + 1)
    t.update(
        role=category,
        target=target,
        lag=np.where(single, dt + 1, 999),
        next_shot=next_shot,
        next_ally=np.where(other & single, theirs, 999),
    )
    named = np.eye(5)[category]
    shooter = t["cur"][q, i]
    delta = shooter[:, None, :2] - t["cur"][:, :, :2]
    base = angle(delta)
    init = t["cur"][:, :, 3]
    off = abs(wrap(base - init))
    # Sample the injury-relative 16-tick lattice only.
    turns = []
    acquire = []
    loads = []
    for gap in [16, 32, 48]:
        at = age + gap
        grid = z["off"].searchsorted(at)
        valid = (z["off"][grid] == at) & (at % 16 == 0)
        x = z["x"][u, grid]
        diff = abs(wrap(x[:, :, 3] - init))
        alive = (x[:, :, 5] > 0) & valid[:, None]
        turns.append((diff[q, i] >= 25) & alive[q, i])
        loads.append((x[q, i, 9] > 0) & alive[q, i])
        centered = abs(wrap(base - x[:, :, 3])) <= 20
        acquire.append((t["quiet"] & alive & (off > 30) & centered & (diff >= 20)).any(1))
    # Add intermediate 16-lattice samples missed by the above when
    # there is no exact pose at that gap.
    for gap in [24, 40]:
        grid = z["off"].searchsorted(age + gap)
        x = z["x"][u, grid]
        alive = (x[:, :, 5] > 0) & ((z["off"][grid] == age + gap) & ((age + gap) % 16 == 0))[:, None]
        diff = abs(wrap(x[:, :, 3] - init))
        turns.append((diff[q, i] >= 25) & alive[q, i])
        loads.append((x[q, i, 9] > 0) & alive[q, i])
        acquire.append((t["quiet"] & alive & (off > 30) & (abs(wrap(base - x[:, :, 3])) <= 20) & (diff >= 20)).any(1))
    y = dict(
        restart=next_shot <= 16,
        silent=next_shot > 64,
        turn=np.logical_or.reduce(turns),
        acquire=np.logical_or.reduce(acquire),
        shoot=(t["quiet"] & events[:, :48].any(1)).any(1),
        danger=(future >= (1 << 10)).any(1),
        lost=(death[u] <= age + 64),
        won=t["win"],
        cover=category == 3,
        retaliate=(category == 3) & ally,
        late_cover=target_soon & (dt + 1 >= 32) & (theirs >= 32),
        spread=category == 2,
        repeat=category == 0,
        no_exchange=category == 4,
        quick_fire=next_shot <= 4,
        quick_hit=single & ~incoming & (dt < 4),
        quick_take=single & incoming & (dt < 4),
        load=(shooter[:, 9] == 0) & np.logical_or.reduce(loads),
    )
    delay = [np.eye(5)[np.where(dt + 1 >= minlead, category, 4)] for minlead in [16, 32]]
    return np.c_[named, *list(y.values()), *delay].astype(float), list(y)


def reports(t):
    # Listener choice uses only cutoff information, preferring a quiet
    # living helper closest to the shooter. No gun identity is inferred.
    q, i = t["q"], t["i"]
    x = t["cur"]
    old = t["last_pose"]
    d = norm(x[q, i, None, :3] - x[:, :, :3])
    eligible = np.where(t["quiet"].any(1)[:, None], t["quiet"], t["helper"])
    listener = np.where(eligible, d, np.inf).argmin(1)
    assert eligible[q, listener].all()
    delta = old[q, i, :2] - old[q, listener, :2]
    theta = angle(delta)
    alpha = np.arange(1, 9, dtype=float) / 8
    xpose = x[:, :, :3]
    ref = old[:, :, :3]
    pose = ref[:, None] + (xpose - ref)[:, None] * alpha[None, :, None, None]
    self_pos = pose[q, :, listener]
    diff = pose - self_pos[:, :, None, :]
    near = (norm(diff) <= 2000) & (listener[:, None] != SLOTS)[:, None, :] & t["recent"][:, 8:]
    friend = (listener[:, None] // 5 == SLOTS // 5)[:, None, :]
    masked = (near & friend).any(2)
    before = norm(old[q, i, :3] - old[q, listener, :3]) <= 2000

    def misses(turn, coarse=False, plain=False):
        side = abs(wrap(angle(diff[:, :, :, :2]) - theta[:, None, None] - turn)) <= 30
        audible = near & side
        if not plain:
            avoid = masked.any(1)[:, None] if coarse else masked
            audible &= ~avoid[:, :, None]
        if not coarse and not plain:
            t["hearing" if turn == 0 else "rotated"] = before[:, None] & audible.any(2)
        return before & ~audible.any((1, 2))

    t.update(
        proxy=misses(0),
        plain=misses(0, plain=True),
        coarse=misses(0, coarse=True),
        shifted=misses(90),
        before=before,
        listener=listener,
    )


def controls(t):
    q, i, j = t["q"], t["i"], t["j"]
    cur = t["cur"]
    old = t["last_pose"]
    prev = t["prev_pose"]
    alive = t["live"]
    ally = t["helper"]
    assailant = (i[:, None] // 5 == SLOTS // 5) & alive
    other = assailant & (i[:, None] != SLOTS)
    victim = alive[q, j]
    target = (j[:, None] // 5 == SLOTS // 5) & alive
    gear = cur[:, :, 7] / 4000
    hp = cur[:, :, 5] / 100
    drop = (old[:, :, 5] - cur[:, :, 5]) / 100
    flash = cur[:, :, 14].clip(0, 1)
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (flash == 0)
    step = norm(cur[:, :, :2] - old[:, :, :2]) / 30
    speed = norm(old[:, :, :2] - prev[:, :, :2]) / 30
    aim = abs(wrap(cur[:, :, 3] - old[:, :, 3]))
    drift = abs(wrap(old[:, :, 3] - prev[:, :, 3]))
    count = t["recent"][:, 8:].sum(1)
    # All shooter current discharge markers explicitly excluded from
    # State. Target HP changes are observable controls.
    count[q, i] = 0

    def roster(m):
        return np.column_stack(
            [(m * x).sum(1) for x in [np.ones_like(hp), hp, cur[:, :, 6] / 100, gear, ready, flash, drop, count, step]]
        )

    a = cur[q, i]
    d = norm(a[:, None, :3] - cur[:, :, :3])
    coarse = t["gap"] / 6
    cycles = t["prev"] - t["prior"]
    prior = abs(cycles - t["gap"]) <= 1
    base = np.c_[
        np.ones(len(q)),
        i // 5,
        t["age"] / 64,
        t["clock"] / 100,
        np.eye(7)[(t["age"] - 16) // 8],
        coarse,
        np.eye(5)[t["gap"] - 4],
        prior,
        t["over"] / 8,
        t["harm"] / 100,
        cycles.clip(0, 30) / 30,
        roster(target),
        roster(assailant),
        gear[q, i],
        gear[q, j],
        hp[q, i],
        hp[q, j],
        drop[q, i],
        drop[q, j],
        a[:, 6] / 100,
        a[:, 10],
        a[:, 11],
        flash[q, i],
        victim,
        victim * flash[q, j],
        victim * ready[q, j],
        d[q, j].clip(max=2500) / 1500 * victim,
        victim * step[q, j],
        victim * count[q, j],
        step[q, i],
        speed[q, i],
        drift[q, i].clip(max=60) / 60,
        t["forward"] / 4,
        t["back"] / 4,
        t["prior_ray"] / 4,
        t["prior_back"] / 4,
        t["hp"][:, :8].any(1),
        t["hp"][:, 8:].any(1),
        t["quiet"].sum(1),
        t["before"],
        np.exp(-d[q, t["listener"]] / 650),
    ]
    # No ammunition delta. An empty active item could be a switch.
    ammo = a[:, 8].clip(0, 60)
    reload = a[:, 9] > 0
    resource = np.c_[
        ammo / 30,
        reload,
        ammo == 0,
        ammo <= 2,
        ammo <= 5,
        ammo > 15,
        ready[q, i],
        reload * victim,
        (ammo == 0) * victim,
        gear[q, i] * (ammo == 0),
    ]
    nearest = np.where(other, d, np.inf).argmin(1)
    wrong = other.any(1) & (count[q, nearest] == 0)

    def pose(x):
        theta = degrees(x)
        reach = np.exp(-norm(x[:, :, :3] - x[q, i, None, :3]) / 650)
        front = np.exp(-theta[q, i, :] / 15)
        back = np.exp(-theta[q, :, i] / 15)
        return reach, front, back

    reach, front, back = pose(cur)
    oldreach, front0, back0 = pose(old)

    def peak(v, m=ally):
        return np.where(m, v, 0.0).max(1)

    new = front - front0
    cover = back - back0
    move = reach - oldreach
    live = t["forward"] > 0
    head = peak(front)
    rival = peak(back)
    rotation = aim[q, i]
    look = np.c_[
        reach[q, j] * victim,
        front[q, j] * victim,
        back[q, j] * victim,
        front[q, j] * live,
        back[q, j] * live,
        front0[q, j] * (old[q, j, 5] > 0),
        peak(front),
        peak(back),
        peak(front0),
        peak(back0),
        peak(front * reach),
        peak(back * reach),
        peak(front * back),
        peak(reach),
        peak(back * ready),
        peak(back * count),
        peak(front * count),
        peak(gear * back),
        peak(reach * count),
        peak(ready * reach),
        peak(reach * step),
        peak(back, t["quiet"]),
        peak(reach, t["quiet"]),
        peak(front, t["quiet"]),
        peak(new),
        peak(cover),
        peak(new * back),
        peak(cover * front),
        peak(move),
        peak(aim.clip(max=50) / 50 * reach),
        rotation.clip(max=45) / 45,
        rotation >= 20,
        victim * new[q, j],
        victim * cover[q, j],
        (rival > 0.3) * head,
        np.sum((back > 0.25) & ally, 1),
        np.sum((front > 0.25) & ally, 1),
    ]
    stop = t["stop"]
    early = ~t["old"][q, :, i].any(1)
    turn = rotation >= 15
    strength = np.c_[
        victim,
        reload,
        ready[q, i],
        ammo <= 2,
        step[q, i],
        turn,
        front[q, j] * victim,
        rival,
        head,
        t["age"] / 64,
        live,
        drop[q, i],
    ]
    tempo = t["shot"].sum(1)
    last_age = np.where(t["shot"], np.arange(7, -1, -1), 8).min(1)
    phase = last_age - t["gap"]
    detail = np.c_[
        stop, tempo, last_age / 8, (phase >= 0) & ~stop, np.exp(-abs(phase)), stop[:, None] * strength, tempo > 1
    ]
    t.update(
        victim=victim,
        turn=turn,
        reload=reload,
        ready=ready[q, i],
        empty=ammo == 0,
        wrong=wrong,
        early=early,
        wall=live,
        risk=rival,
        aim=head,
        loss=drop[q, i],
        duration=rotation,
    )

    # Ablate exact timing while preserving interruption, count and
    # interruption interactions. Approximate due times under the
    # observed previous beat using no later discharge.
    def force(s):
        return np.c_[s > 0, s, s > 1, (s == 0)[:, None] * strength]

    def pulse(s, a):
        wait = t["gap"] - a
        soon = (wait <= 3) & (s > 0)
        expire = (wait <= 0) & (s > 0)
        return np.c_[force(s), a / 8, np.exp(-abs(wait)), expire, soon, wait.clip(0, 8) / 8, soon[:, None] * strength]

    delay = t["recent"][:, 4:12][q, :, i]
    old_age = np.where(delay, np.arange(7, -1, -1), 8).min(1)
    forecast = t["over"] % t["gap"]
    heard = t["hearing"]
    heard_age = np.where(heard, np.arange(7, -1, -1), 8).min(1)
    rotated = t["rotated"]
    across_age = np.where(rotated, np.arange(7, -1, -1), 8).min(1)
    meter = dict(
        across=pulse(rotated.sum(1), across_age),
        count=force(tempo),
        pulse=pulse(tempo, last_age),
        heard=pulse(heard.sum(1), heard_age),
        projected=pulse(tempo, np.where(stop, 8, forecast)),
        delay=pulse(delay.sum(1), old_age),
    )
    return base, resource, look, detail, meter


def fit(t, y):
    reports(t)
    base, gear, look, detail, meter = controls(t)
    stop = t["stop"]
    state = np.c_[base, gear, look]
    forms = dict(
        sparse=base, look=np.c_[base, look], state=state, pause=np.c_[base, look, stop], detail=np.c_[state, detail]
    )
    for k in ["stop", "wrong", "early", "proxy", "shifted", "plain", "coarse"]:
        forms["break" if k == "stop" else k] = np.c_[state, t[k]]
    forms.update({k: np.c_[state, v] for k, v in meter.items()})
    forms["both"] = np.c_[state, t["proxy"], stop]
    pred = {k: {} for k in t["folds"]}
    for key, form in forms.items():
        assert np.isfinite(form).all()
        out = ridge(form, y, np.ones(len(y), bool), t["group"], t["folds"], 32, True)
        for split, p in out.items():
            p = p.clip(0.0001, 0.9999)
            for start in [0, y.shape[1] - 10, y.shape[1] - 5]:
                part = p[:, start : start + 5]
                part /= part.sum(1, keepdims=True)
            pred[split][key] = p
    return pred


def evaluate(t, y, keys, bank):
    result = []
    rows = t["q"]
    frame = t["frame"]
    first = np.zeros(len(rows), bool)
    first[alerts(t, 0, rows >= 0, t["age"])] = True
    sub = dict(
        stopped=t["stop"],
        continued=~t["stop"],
        ready=t["ready"],
        victim=t["victim"],
        after_loss=~t["victim"],
        first=first,
        at16=t["age"] == 16,
        far=~t["before"],
        near=t["before"],
        open_ray=t["wall"],
        reload=t["reload"],
    )
    order = [
        ("break", "state"),
        ("pause", "look"),
        ("state", "look"),
        ("look", "sparse"),
        ("detail", "break"),
        ("break", "wrong"),
        ("break", "early"),
        ("proxy", "state"),
        ("proxy", "shifted"),
        ("coarse", "state"),
        ("plain", "state"),
        ("both", "proxy"),
        ("count", "break"),
        ("pulse", "state"),
        ("pulse", "count"),
        ("pulse", "projected"),
        ("pulse", "delay"),
        ("heard", "proxy"),
        ("heard", "state"),
        ("pulse", "heard"),
        ("heard", "across"),
    ]
    for split, pred in bank.items():
        for model, ref in order:
            p = pred[model]
            q = pred[ref]
            for j, k in enumerate(["fight"] + keys + ["delayed16", "delayed32"]):
                if (
                    split != "strict"
                    and model not in ["break", "pulse", "heard"]
                    and k not in ["fight", "turn", "restart", "won"]
                ):
                    continue
                if k in ["delayed16", "delayed32"]:
                    start = y.shape[1] - (10 if k == "delayed16" else 5)
                    sl = slice(start, start + 5)
                    col = start + 3
                else:
                    col = 3 if j == 0 else j + 4
                    sl = slice(5) if j == 0 else slice(col, col + 1)
                b = ((p[:, sl] - y[:, sl]) ** 2).sum(1)
                old = ((q[:, sl] - y[:, sl]) ** 2).sum(1)
                subsets = {"all": rows}
                if (
                    split == "strict"
                    and (model, ref) in [("break", "state"), ("proxy", "state"), ("pulse", "state"), ("pulse", "count")]
                    and k in ["fight", "cover", "restart", "won", "quick_hit"]
                ):
                    subsets.update({name: np.flatnonzero(mask) for name, mask in sub.items()})
                for name, idx in subsets.items():
                    if len(idx) == 0:
                        continue
                    gap = old[idx] - b[idx]
                    result.append(
                        dict(
                            test=k,
                            subset=name,
                            model=model,
                            ref=ref,
                            split=split,
                            n=len(idx),
                            events=int(y[idx, col].sum()),
                            rate=y[idx, col].mean(),
                            expected=p[idx, col].mean(),
                            err=b[idx].mean(),
                            prev=old[idx].mean(),
                            gain=gap.mean(),
                            **stats(frame.iloc[idx], gap),
                        )
                    )
    for model in ["state", "break", "proxy", "heard", "pulse"]:
        for k, levels in [
            ("cover", [0.2, 0.35, 0.5]),
            ("restart", [0.8, 0.9]),
            ("silent", [0.5, 0.75]),
            ("quick_hit", [0.25, 0.40]),
        ]:
            col = keys.index(k) + 5
            p = bank["strict"][model][:, col]
            for lev in levels:
                idx = alerts(t, 0, p >= lev, p)
                good = idx[y[idx, col] == 1]
                if not len(good):
                    continue
                lead = t["lag" if k in ["cover", "quick_hit"] else "next_shot"][good]
                result.append(
                    dict(
                        test=k,
                        subset="alarm",
                        model=model,
                        ref="none",
                        split="strict",
                        n=len(idx),
                        level=lev,
                        events=len(good),
                        rate=len(good) / len(idx),
                        expected=p[idx].mean(),
                        ticks=np.median(lead) if k != "silent" else np.nan,
                        early_hits=y[good, 5 + keys.index("late_cover")].sum() if k == "cover" else np.nan,
                    )
                )
    for model, mask in [("stopped", t["stop"]), ("continued", ~t["stop"])]:
        for key in ["reload", "empty", "victim", "turn"]:
            result.append(
                dict(
                    test=key,
                    model=model,
                    ref="none",
                    split="descriptive",
                    subset="at_read",
                    n=mask.sum(),
                    events=t[key][mask].sum(),
                    rate=t[key][mask].mean(),
                )
            )
    for model in ["plain", "proxy", "shifted", "coarse"]:
        idx = t["before"] & t[model]
        result.append(
            dict(
                test="observed_break",
                model=model,
                ref="actual",
                split="descriptive",
                subset="near",
                n=idx.sum(),
                events=t["stop"][idx].sum(),
                rate=t["stop"][idx].mean(),
                prior=t["stop"][t["before"]].mean(),
                eligible=t["before"].sum(),
            )
        )
    return pd.DataFrame(result)


def matched(t, y, keys):
    # Conditional descriptives. Same phase, live target, funding,
    # open line, ammo/reload and aim context. Weight by overlap.
    q, i = t["q"], t["i"]
    shooter = t["cur"][q, i]
    cols = np.c_[
        t["age"] // 24,
        t["gap"] > 6,
        t["victim"],
        t["wall"],
        shooter[:, 7] >= 2500,
        t["ready"],
        t["risk"] > 0.30,
        t["aim"] > 0.30,
        t["turn"],
        t["loss"] > 0,
    ]
    codes = pd.factorize(pd.MultiIndex.from_arrays(cols.T))[0]
    m = codes.max() + 1
    series = pd.factorize(t["frame"].series)[0]
    n = series.max() + 1
    rng = np.random.default_rng(195)
    draws = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=1000)])

    def cells(values):
        tab = np.zeros((n, m))
        np.add.at(tab, (series, codes), values)
        return draws @ tab

    stop = t["stop"]
    left, right = cells(stop), cells(~stop)
    total = (left + right).clip(min=1)
    size = (left * right / total).sum(1)
    used = (left[0] * right[0] > 0)[codes]
    output = []
    for j, name in enumerate(keys):
        target = y[:, 5 + j]
        one = (cells(target * stop) * right / total).sum(1) / size
        two = (cells(target * ~stop) * left / total).sum(1) / size
        low, high = np.quantile(one - two, [0.025, 0.975])
        output.append(
            dict(
                test=name,
                subset="overlap",
                model="stopped",
                ref="continued",
                split="descriptive",
                n=used.sum(),
                eligible=(used & stop).sum(),
                rate=one[0],
                prior=two[0],
                contrast=one[0] - two[0],
                series_low=low,
                series_high=high,
            )
        )
    return pd.DataFrame(output)


def examples(t, bank, y, keys):
    pred = bank["strict"]
    for kind in ["cover", "silent", "quick_hit"]:
        col = keys.index(kind) + 5
        p = pred["break" if kind != "quick_hit" else "pulse"][:, col]
        q = pred["state"][:, col]
        screen = (p >= (0.25 if kind == "cover" else 0.55)) & t["stop"] & t["proxy"]
        if kind == "quick_hit":
            screen = p >= 0.30
        idx = alerts(t, 0, screen, p)
        for label in [1, 0]:
            sel = idx[y[idx, col] == label]
            if not len(sel):
                continue
            for k in sel[np.argsort(q[sel] - p[sel])[:2]]:
                f = t["frame"].iloc[k]
                print(
                    kind,
                    label,
                    "r",
                    t["r"][k],
                    f["demo"],
                    f["round"],
                    f["map"],
                    "read,wound",
                    t["tick"][k],
                    t["wound"][k],
                    "i j listener",
                    *[slot(t[key][k]) for key in ["i", "j", "listener"]],
                    "last two",
                    t["prev"][k] - t["age"][k],
                    t["last"][k] - t["age"][k],
                    "new shots",
                    np.flatnonzero(t["shot"][k]) - 7,
                    "ammo",
                    t["cur"][k, t["i"][k], 8],
                    "reload",
                    t["reload"][k],
                    "state model proxy",
                    q[k].round(3),
                    p[k].round(3),
                    pred["proxy"][k, col].round(3),
                    "role,target",
                    t["role"][k],
                    slot(t["target"][k]) if t["role"][k] < 4 else "-",
                    "hit,shot,other shot",
                    t["lag"][k],
                    t["next_shot"][k],
                    t["next_ally"][k],
                )


def main():
    t, (y, keys) = assemble()
    bank = fit(t, y)
    table = pd.concat([evaluate(t, y, keys, bank), matched(t, y, keys)], ignore_index=True)
    table.to_csv(OUT / "zoisitecue.csv", index=False, float_format="%.9f")
    k = (table.split == "strict") & (table.subset == "all") & (table.model == "break") & (table.ref == "state")
    print(table.loc[k, ["test", "n", "err", "prev", "gain", "series_low", "series_high"]].to_string(index=False))
    examples(t, bank, y, keys)


if __name__ == "__main__":
    main()

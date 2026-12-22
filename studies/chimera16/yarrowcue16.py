"""Yarrow. At a teammate's injury, which off-axis bearing is acquired first?

Development spectator test. Start at fresh gun injuries before planting
with both participants alive. A teammate of the injured player is quiet
if they neither fired a gun nor exchanged opposing HP in ages 0..31.
The shooter and at least one other living opponent must both be within
2000 units and 20..140 degrees from this listener's current yaw. Among
alternatives at least 35 degrees away from the shooter's bearing, choose
the closest match on absolute yaw error and range. The two candidates
are put in ascending roster order. Each qualifying injury-listener
combination counts once. No later events or actions select the sample.

Primary fixed before scoring: strict three-state summed Brier for which
frozen horizontal bearing the listener first reaches within 12 degrees
on ticks +8,+16,...,+48. A listener must still be alive at the sample.
No turn and early round ends retain null. The opponent need not remain
alive. A measured rotation can pass through a bearing by accident.
Compare Geometry to Cue, which adds recent candidate-specific step and
gun emissions. Geometry includes contestant and listener poses, prior
aim, turn, motion, equipment, cue-independent ray proxies, the injured
teammate's location, proximity and sight. It receives neither the shooter
flag nor discharge counts. No camera or gameplay inputs from the future.

Other tests exploratory. Role identifies the actual shooter explicitly.
Wrong exchanges the fitted Cue's emission inputs at inference. Earlier
uses older cue windows at fit and test. Silence pools emissions, discarding
identity. Separate steps, gunshots, and visual controls are refits. The
step radius proxy applies a 1100-unit threshold to estimated distance at
emission. No obstruction or masking model or actual perception reports.
A gun message is not a direction-of-aim label. Clear means a potential
ray unblocked by static walls or proxy smoke. The samples do not
distinguish reactions to sound, sight, teammate information or planning.

Within +192, First asks which of the two enemies first exchanges gun HP
with this listener, with earlier unrelated or tied contacts scored null.
Give and Take specify the listener's side of this exchange. Clean requires
no personal discharge or opposing HP before +64. Other outcomes and
earlier leading observations only inform labels, training or diagnostics. Mixture trains a Clean
model conditional on Turn, then integrates over Role's held Turn
probabilities. Observed plugs in the actual future Turn, a diagnostic
upper comparator that is never eligible for alerts. Hold requires two
consecutive aligned samples by +48. No_sight drops the explicit ray,
view and flash columns. Ridge penalty 80, standardize inside folds.

A separate half-second update requires a quiet listener through +32
and listener plus both alternatives still alive then. First32 scores
the next exchange through impact+192. Late32 also requires listener
quiet through impact+95. Stale refits impact inputs on this same cohort.
Lines refreshes both opponents, visual rays and listener movement while
keeping listener heading fixed. Turned adds the first bearing reached by
+32. Follow adds actual heading and deceleration. Swap exchanges those
updates between the two candidates at inference. After observing fewer
late gains, Timing fits a conditional quiet-through-95 probability on
the First32 training contacts, applying it to every hypothesized link
and multiplying by Follow First32. Price swaps the two discount rates.
Both recompute null and use no observed future event for testing. Alerts pick the highest
named score at the first qualifying clock per round. Budget100 chooses
its threshold retrospectively. Matched shares the first clock under
either named forecast. Turn timing is measured at the first sampled
alignment, not reaction onset. All times are relative to each forecast.
Strict excludes map, event and teams. Refits on maps, teams and extra
are overlapping development checks. Higher gain lowers loss. Series
intervals hold forecasts fixed. Examples use 1-based T and CT slots.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from irokocue16 import logistic
from nyssacue16 import law
from peonycue16 import slot
from recoverfield16 import rays
from rippleaway16 import changed
from scipy.special import expit
from teakcue16 import stats


def wrap(v):
    return (v + 180) % 360 - 180


def norm(delta):
    return np.linalg.norm(delta, axis=-1)


def bearing(delta):
    return np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))


def load():
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        np.testing.assert_array_equal(off[:12], [-64, -32, -16, -8, -1, 0, 8, 16, 24, 32, 40, 48])
        x = f["x"][:, :12]
        idx = np.arange(len(x))
        good = (x[idx, 5, f["i"], 5] > 0) & (x[idx, 5, f["j"], 5] > 0)
        g = {k: f[k][good] for k in ("r", "tick", "i", "j", "start", "remaining", "dmg")}
        g.update(pose=x[good, :6], future=x[good, 6:])
    assert len(g["r"]) == 10981
    with np.load(OUT / "rippleaway-local.npz") as f:
        for k in ("r", "tick", "i", "j"):
            np.testing.assert_array_equal(g[k], f[k])
        g.update(wall=f["wall"], clear=f["wall"] & ~f["screen"])
    with np.load(OUT / "islegrid-local.npz") as f:
        idx = np.searchsorted(f["r"], g["r"])
        np.testing.assert_array_equal(f["r"][idx], g["r"])
        g["folds"] = {
            s: (f[s + "_train"][:, idx], f[s + "_test"][:, idx]) for s in ("strict", "maps", "teams", "extra")
        }
    # Current poses only as fallback if a past observation is absent.
    p = g["pose"]
    missing = (p[..., 5] <= 0) & (p[:, 5:6, :, 5] > 0)
    p[missing] = np.broadcast_to(p[:, 5:6], p.shape)[missing]
    return g


def scan(g):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
        assert len(f["done"]) == 83
    n = len(g["r"])
    history = np.zeros((n, 10, 2, 2), int)
    ages = np.full_like(history, 999)
    quiet = np.ones((n, 10), bool)
    hz = np.full((n, 10, 10), 999)
    death = hz.copy()
    first = np.full((n, 10), 999)
    for k, (row, when) in enumerate(zip(g["r"], g["tick"], strict=True)):
        l, h = np.searchsorted(raw[:, 0], [row, row + 1])
        _, at, i, j, gun, typ, hp = raw[l:h].T
        dt = at - when
        opposing = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hurt = opposing & (typ == 0) & (hp > 0)
        shot = (typ == 2) & (gun == 1) & (i >= 0)
        step = (typ == 3) & (i >= 0)
        prior = (dt >= -31) & (dt <= 0)
        quiet[k, i[(shot | hurt) & prior]] = False
        quiet[k, j[hurt & prior]] = False
        for a, flag in enumerate([shot, step]):
            use = flag & (dt >= -63) & (dt <= 0)
            age = -dt[use]
            key = (i[use], age // 32)
            np.add.at(history[k, :, :, a], key, 1)
            np.minimum.at(ages[k, :, :, a], key, age)
        future = (dt > 0) & (dt <= 192)
        for record, edge in [(hz, hurt), (death, opposing & (typ == 1))]:
            use = future & edge & (gun == 1)
            np.minimum.at(record[k], (i[use], j[use]), dt[use])
        for actor, event in ((i, shot | hurt), (j, hurt)):
            use = future & event
            np.minimum.at(first[k], actor[use], dt[use])
    g.update(ages=ages, history=history, quiet=quiet, hz=hz, death=death, first=first)


def select(g):
    x = g["pose"][:, 5]
    live = x[..., 5] > 0
    slots = np.arange(10)
    listener = live & (g["j"][:, None] // 5 == slots // 5) & (g["j"][:, None] != slots) & g["quiet"]
    q, v = np.where(listener)
    index = np.arange(len(q))
    i = g["i"][q]
    offset = x[q, :, :3] - x[q, v, None, :3]
    angle = bearing(offset)
    error = wrap(angle - x[q, v, 3, None])
    dist = norm(offset)
    eligible = (
        live[q] & (i[:, None] // 5 == slots // 5) & (dist <= 2000) & (np.abs(error) >= 20) & (np.abs(error) <= 140)
    )
    apart = np.abs(wrap(angle - angle[index, i, None]))
    match = np.abs(np.abs(error) - np.abs(error[index, i, None])) / 30 + np.abs(dist - dist[index, i, None]) / 500
    choice = np.where(eligible & (apart >= 35), match, np.inf)
    use = np.flatnonzero(eligible[index, i] & np.isfinite(choice.min(1)))
    alt = choice[use].argmin(1)
    pair = np.sort(np.c_[i[use], alt], 1)
    shift = angle[use[:, None], pair]
    gap = dist[use[:, None], pair]
    q, v = q[use], v[use]
    role = pair == g["i"][q, None]
    assert (role.sum(1) == 1).all()
    frame = development()[0].iloc[g["r"][q]].reset_index(drop=True)
    frame["seconds"] = (g["tick"][q] - g["start"][q]) / 64
    print("listeners", len(q), "injuries", len(np.unique(q)), flush=True)
    return dict(q=q, v=v, pair=pair, shift=shift, gap=gap, role=role, frame=frame)


def targets(g, z):
    q, v, j = z["q"], z["v"], z["pair"]
    pos = g["future"][q, :, v]
    elapsed = 8 * np.arange(1, 7)
    alive = (pos[:, :, 5] > 0) & (elapsed <= g["remaining"][q, None])
    error = np.abs(wrap(pos[:, :, 3, None] - z["shift"][:, None, :]))
    reaches = (error <= 12) & alive[:, :, None]
    assert (reaches.sum(2) <= 1).all()

    def earliest(flag):
        times = np.where(flag, elapsed[: flag.shape[1]][None, :, None], 999).min(1)
        first = times.min(1)
        return np.where(first <= 48, times.argmin(1), 2), first

    turn, time = earliest(reaches)
    hold, _ = earliest(reaches[:, :-1] & reaches[:, 1:])
    edge = g["hz"][q, v]
    incoming = g["hz"][q, :, v]
    first = np.minimum(edge, incoming).min(1)
    unique = ((edge == first[:, None]).sum(1) + (incoming == first[:, None]).sum(1)) == 1
    own = first == edge.min(1)
    actor = np.minimum(edge, incoming).argmin(1)
    correct = (j == actor[:, None]) & unique[:, None] & (first <= 192)[:, None]
    hurt = np.where(correct.any(1), correct.argmax(1), 2)
    give = np.where(own, hurt, 2)
    take = np.where(~own, hurt, 2)
    lead = g["first"][q, v]
    clean = np.where(lead >= 64, hurt, 2)
    z.update(time=time, first=first, actor=actor, lead=lead)
    return dict(turn=turn, hold=hold, first=hurt, give=give, take=take, clean=clean)


def features(g, z):
    q, v, j = z["q"], z["v"], z["pair"]
    row = q[:, None]
    k = v[:, None]
    victim = g["j"][q, None]
    h = g["pose"]
    p = h[:, 5]
    x = p[:, :, :3]
    source = x[row, j]
    listener = x[row, k]
    friend = x[row, victim]
    delta = source - listener
    shift = z["shift"]
    gap = z["gap"]
    aim = wrap(shift - p[row, k, 3])
    separation = np.abs(wrap(shift - shift[:, ::-1]))
    old = wrap(shift - h[row, 3, k, 3])
    older = wrap(shift - h[row, 2, k, 3])
    energy = np.abs(wrap(p[row, k, 3] - h[row, 3, k, 3]))
    actual = np.abs(aim)
    toward = np.abs(old) - actual
    aim_at_listener = np.abs(wrap(shift + 180 - p[row, j, 3]))
    aim_at_friend = np.abs(wrap(bearing(friend - source) - p[row, j, 3]))
    friend_dir = np.abs(wrap(bearing(friend - listener) - shift))
    officer = norm(friend - source)
    flash = changed(h, 5)
    clear = g["clear"][row, 1, k, j]
    reverse = g["clear"][row, 1, j, k]
    past = g["clear"][row, 0, k, j]
    wall = g["wall"][row, 1, k, j]
    usable = clear & ~flash[row, k]
    view = usable & (actual <= 52)
    inbound = reverse & (aim_at_listener < 52) & ~flash[row, j]
    allies = g["clear"][row, 1, victim, j]
    older_fire = p[row, j, 8] > 0
    own = listener - h[row, 2, k, :3]
    movement = source - h[row, 2, j, :3]
    direction = delta / gap[:, :, None].clip(min=1)
    approach = (own * direction).sum(2)
    approach2 = -(movement * direction).sum(2)
    speed = 4 * norm(own)
    pre = 4 * norm(h[row, 2, k, :3] - h[row, 1, k, :3])
    ready = (p[row, k, 8] > 0) & (p[row, k, 9] == 0)
    brake = pre - speed

    def group(*fields):
        return np.stack(np.broadcast_arrays(*fields, actual)[:-1], axis=2).astype(float)

    poses = group(
        actual,
        np.exp(-actual / 28),
        gap,
        np.exp(-gap / 800),
        np.abs(delta[:, :, 2]),
        approach,
        approach2,
        speed,
        brake,
        norm(movement),
        toward,
        toward.clip(-12, 12),
        energy,
        np.abs(older) - np.abs(old),
        np.sign(aim) * wrap(p[row, k, 3] - h[row, 3, k, 3]),
        np.exp(-aim_at_listener / 20),
        np.exp(-aim_at_friend / 20),
        friend_dir,
        officer,
        norm(friend - listener),
        separation,
        (v[:, None] < 5),
        ready,
        older_fire,
        p[row, k, 5],
        p[row, k, 7],
        p[row, k, 10],
        p[row, j, 7],
    )
    visual = group(clear, view, inbound, past, wall, allies, flash[row, k], flash[row, j], view * np.exp(-actual / 28))

    def cues(period):
        ages = g["ages"][row, j, period]
        gun = ages[:, :, 0]
        step = ages[:, :, 1]
        lag = step.clip(max=64)
        poses = np.array([0, 8, 16, 32, 64])
        slot = np.array([5, 3, 2, 1, 0])
        band = np.searchsorted(poses, lag, side="right").clip(1, 4)
        f = ((lag - poses[band - 1]) / (poses[band] - poses[band - 1]))[:, :, None]

        def locate(actor):
            return h[row, slot[band - 1], actor, :3] * (1 - f) + h[row, slot[band], actor, :3] * f

        dist = norm(locate(k) - locate(j))
        pulse = (step < 999) & (dist <= 1100)
        age = gun - 32 * period
        shot = gun < 999
        sounds = group(
            shot,
            (age <= 8),
            shot * np.exp(-gap / 1200),
            np.log1p(g["history"][row, j, period, 0]),
            pulse,
            pulse & (step - 32 * period <= 12),
        )
        return sounds, pulse, gun

    sound, step, gun = cues(0)
    prev, _, _ = cues(1)
    role = group(z["role"])
    action = group(
        z["role"] * usable,
        z["role"] * np.exp(-gap / 800),
        z["role"] * toward,
        z["role"] * (gun <= 8),
        z["role"] * speed,
        z["role"] * allies,
    )

    def combine(*args):
        return np.concatenate(args, axis=2)

    base = combine(poses, visual)
    both = combine(base, sound)
    pooled = np.repeat(sound.sum(1, keepdims=True), 2, axis=1)
    z.update(
        clear=clear,
        view=view,
        inbound=inbound,
        prior=past,
        step=step,
        gun=gun,
        aim=aim,
        brake=brake[:, 0],
        speed=speed[:, 0],
        toward=toward,
        friend=officer,
    )
    return dict(
        geometry=base,
        cue=both,
        role=combine(both, role),
        action=combine(both, role, action),
        wrong=combine(base, sound[:, ::-1]),
        old=combine(base, prev),
        silence=combine(base, pooled),
        gun=combine(base, sound[:, :, :4]),
        step=combine(base, sound[:, :, 4:]),
        no_sight=combine(poses, sound),
        pose=poses,
        identity=combine(base, role),
    )


def standard(raw, train):
    x = raw[train].reshape(-1, raw.shape[2])
    m = x.mean(0)
    s = x.std(0)
    return ((raw - m) / np.where(s > 1e-5, s, 1)).clip(-6, 6)


def fit(x, target):
    n = len(target)
    u = x.reshape(2 * n, -1)
    train = np.c_[np.ones(2 * n), u]
    true = (target[:, None] == np.arange(2)).ravel().astype(float)
    return law(train, np.arange(n).repeat(2), true, 80)


def predict(x, beta):
    score = beta[0] + x @ beta[1:]
    weight = np.c_[np.exp(score.clip(-40, 40)), np.ones(len(score))]
    return weight / weight.sum(1, keepdims=True)


def add(x, status):
    aligned = status[:, None] == np.arange(2)
    other = aligned[:, ::-1]
    return np.concatenate([x, aligned[:, :, None], other[:, :, None]], axis=2)


def refit(g, z, mat, y, split):
    train, test = g["folds"][split]
    q = z["q"]
    bank = {}
    n = len(q)
    for task in y:
        if task.endswith("32"):
            continue
        keys = ["geometry", "cue", "role"]
        if task == "turn" and split == "strict":
            keys = list(mat)
        if task not in ("turn", "first", "clean") and split != "strict":
            continue
        if task == "clean":
            keys += ["mixture", "observed"]
        bank[task] = {name: np.zeros((n, 3)) for name in keys}
    for train_mask, test_mask in zip(train, test, strict=True):
        a, b = train_mask[q], test_mask[q]
        if not b.any():
            continue
        assert not (a & b).any()
        for key in bank["turn"]:
            if key == "wrong":
                continue
            x = standard(mat[key], a)
            for task, labels in y.items():
                if task not in bank or key not in bank[task]:
                    continue
                beta = fit(x[a], labels[a])
                bank[task][key][b] = predict(x[b], beta)
                if key == "cue" and "wrong" in bank[task]:
                    swapped = x[b].copy()
                    swapped[:, :, -6:] = swapped[:, ::-1, -6:]
                    bank[task]["wrong"][b] = predict(swapped, beta)
            if key == "role":
                turn = y["turn"]
                beta = fit(add(x[a], turn[a]), y["clean"][a])
                mass = bank["turn"][key][b]
                prices = np.stack([predict(add(x[b], np.full(b.sum(), j)), beta) for j in range(3)], 1)
                bank["clean"]["mixture"][b] = (mass[:, :, None] * prices).sum(1)
                bank["clean"]["observed"][b] = prices[np.arange(b.sum()), turn[b]]
    used = test[:, q].any(0)
    assert used.sum() == test[:, q].sum()
    for group in bank.values():
        for p in group.values():
            np.testing.assert_allclose(p.sum(1), used)
    return used, bank


def update(g, z, x, y):
    q, v, j = z["q"], z["v"], z["pair"]
    frame = z["frame"]
    p = g["future"][:, 3]
    fresh = p[q, v, 5] > 0
    fresh &= (p[q[:, None], j, 5] > 0).all(1) & (z["lead"] > 32) & (g["remaining"][q] >= 32)
    ix = np.where(fresh)[0]
    sub = frame.iloc[ix].reset_index(drop=True)
    walls, smoke = rays(sub, p[q[ix]], sub.seconds.to_numpy() + 0.5)
    seen = np.zeros_like(j, bool)
    danger = seen.copy()
    line = walls & ~smoke
    ar = np.arange(len(ix))[:, None]
    seen[ix] = line[ar, v[ix, None], j[ix]]
    danger[ix] = line[ar, j[ix], v[ix, None]]
    me = p[q, v]
    outside = p[q[:, None], j]
    delta = outside[:, :, :3] - me[:, None, :3]
    gap = norm(delta)
    shift = bearing(delta)
    old = g["pose"][q, 5, v]
    distance = norm(me[:, :3] - old[:, :3])
    turn = np.abs(wrap(shift - me[:, 3, None]))
    initial = np.abs(wrap(shift - old[:, 3, None]))
    threat = np.abs(wrap(shift + 180 - outside[:, :, 3]))
    speed = norm(me[:, :2] - g["future"][q, 1, v, :2]) * 4
    slowing = z["speed"] - speed
    before = z["time"] <= 32
    facing = (y["turn"][:, None] == np.arange(2)) & before[:, None]
    stopping = facing & (speed[:, None] < 45)
    signal = np.exp(-turn / 20)

    def terms(*raw):
        return np.stack(np.broadcast_arrays(*raw, gap)[:-1], 2)

    refresh = terms(
        seen,
        danger,
        gap,
        initial,
        np.exp(-initial / 20),
        np.exp(-threat / 20),
        danger * np.exp(-threat / 20),
        outside[:, :, 5],
        distance[:, None],
        speed[:, None],
    )
    rotate = terms(
        turn,
        signal,
        seen * signal,
        signal * np.exp(-gap / 800),
        facing,
        stopping,
        facing * slowing[:, None],
        signal * np.exp(-threat / 20),
    )
    stale = x["role"]
    rays_now = np.concatenate([stale, refresh], 2)
    update = np.concatenate([rays_now, rotate], 2)
    coarse = np.concatenate([rays_now, terms(facing, stopping)], 2)
    panels = dict(stale=stale, lines=rays_now, turned=coarse, follow=update)
    z.update(fresh=fresh, now=turn, now_clear=seen, stopping=stopping, facing=facing)
    y.update(first32=y["first"], late32=np.where(z["lead"] >= 96, y["first"], 2))
    return panels


def refit_update(g, z, now, y, split):
    q = z["q"]
    n = len(q)
    train, test = g["folds"][split]
    fitted = {}
    for task in ("first32", "late32"):
        names = ["stale", "lines", "follow"]
        if split == "strict":
            names += ["turned", "swap"]
        if task == "late32":
            names += ["timing", "price"]
        fitted[task] = {k: np.zeros((n, 3)) for k in names}
    for tr, te in zip(train, test, strict=True):
        a = tr[q] & z["fresh"]
        b = te[q] & z["fresh"]
        if not b.any():
            continue
        for key in now:
            if key not in fitted["first32"]:
                continue
            matrix = standard(now[key], a)
            for task, bank in fitted.items():
                beta = fit(matrix[a], y[task][a])
                bank[key][b] = predict(matrix[b], beta)
                if key == "follow" and "swap" in bank:
                    swapped = matrix[b].copy()
                    swapped[:, :, -8:] = matrix[b][:, ::-1, -8:]
                    bank["swap"][b] = predict(swapped, beta)
            if key == "follow":
                active = np.where(a & (y["first32"] < 2))[0]
                true = y["first32"][active]
                u = matrix[active, true]
                beta = logistic(np.c_[np.ones(len(u)), u], z["lead"][active] >= 96, penalty=80)
                quiet = expit(beta[0] + matrix[b] @ beta[1:])
                for method, rate in (("timing", quiet), ("price", quiet[:, ::-1])):
                    mass = fitted["first32"]["follow"][b, :2] * rate
                    fitted["late32"][method][b] = np.c_[mass, 1 - mass.sum(1)]
    return fitted


def assess(z, used, y, models, split, rows):
    actual = z["role"].argmax(1)
    hidden = ~z["clear"].any(1)
    opposite = np.sign(z["aim"][:, 0]) != np.sign(z["aim"][:, 1])
    similar = np.abs(z["gap"][:, 0] - z["gap"][:, 1]) <= 500
    similar &= np.abs(np.diff(np.abs(z["aim"]), axis=1)[:, 0]) <= 30
    for task, bank in models.items():
        label = y[task]
        truth = np.eye(3)[label]
        valid = used & z["fresh"] if task.endswith("32") else used
        for p in bank.values():
            np.testing.assert_allclose(p.sum(1), valid)
        scores = {k: ((p - truth) ** 2).sum(1) for k, p in bank.items()}
        if task.endswith("32"):
            pairs = [(k, "follow") for k in ("stale", "lines", "turned", "swap")]
            pairs += [
                ("lines", "turned"),
                ("stale", "lines"),
                ("follow", "timing"),
                ("price", "timing"),
                ("stale", "timing"),
            ]
        else:
            pairs = [(k, "cue") for k in bank if k not in ("cue", "mixture", "observed")]
            pairs += [("geometry", "role"), ("pose", "geometry"), ("role", "mixture"), ("role", "observed")]
        for ref, key in pairs:
            if ref not in bank or key not in bank:
                continue
            a, b = bank[ref], bank[key]
            scopes = {"all": valid}
            if task == "turn" and ref == "geometry" and key == "cue" and split == "strict":
                scopes.update(
                    hidden=valid & hidden,
                    open=valid & ~hidden,
                    matched=valid & similar,
                    opposed=valid & opposite,
                    one=valid & ((z["gun"] < 999).sum(1) == 1),
                )
            for scope, m in scopes.items():
                u, w = scores[ref][m], scores[key][m]
                good = label[m] != 2
                old = a[m, :2].argmax(1) == label[m]
                new = b[m, :2].argmax(1) == label[m]
                j = np.arange(m.sum())
                truth_prob = b[m][j, label[m]]
                rec = dict(
                    split=split,
                    task=task,
                    ref=ref,
                    model=key,
                    scope=scope,
                    n=m.sum(),
                    events=good.sum(),
                    old=old.sum(),
                    correct=new.sum(),
                    base=u.mean(),
                    score=w.mean(),
                    gain=(u - w).mean(),
                    forecast=1 - b[m, 2].mean(),
                    nll=-np.log(truth_prob.clip(min=1e-12)).mean(),
                    shooter=((label[m] == actual[m]) & new).sum(),
                    **stats(z["frame"].loc[m], u - w),
                )
                rows.append(rec)
                if split == "strict" or (ref, key) in [("geometry", "cue"), ("lines", "follow")]:
                    print(
                        "fit",
                        split,
                        task,
                        scope,
                        ref,
                        key,
                        rec["events"],
                        rec["old"],
                        rec["correct"],
                        *[round(rec[k], 7) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )
                if (ref, key) in (("geometry", "cue"), ("lines", "follow")):
                    d = old[good].astype(float)
                    e = new[good].astype(float)
                    rows.append(
                        dict(
                            split=split,
                            task=task + "_choice",
                            scope=scope,
                            ref=ref,
                            model=key,
                            n=len(d),
                            base=d.mean(),
                            score=e.mean(),
                            gain=(e - d).mean(),
                            **stats(z["frame"].loc[m].iloc[good], e - d),
                        )
                    )


def diagnostics(g, z, y, rows):
    role = z["role"].argmax(1)
    raw = np.arange(len(role))
    alt = 1 - role
    chosen = y["turn"]
    quiet = z["fresh"]
    fresh = z["gun"][raw, role] <= 8
    opposes = np.sign(z["aim"][:, 0]) != np.sign(z["aim"][:, 1])
    same = np.abs(z["gap"][:, 0] - z["gap"][:, 1]) <= 500
    same &= np.abs(np.diff(np.abs(z["aim"]), axis=1)[:, 0]) <= 30
    hidden = ~z["clear"].any(1)
    masks = dict(
        all=np.ones(len(raw), bool),
        hidden=hidden,
        opposed=opposes,
        tight=same,
        similar_hidden=same & hidden,
        shooter_only=z["clear"][raw, role] & ~z["clear"][raw, alt],
        other_only=z["clear"][raw, alt] & ~z["clear"][raw, role],
        new=hidden & fresh & (z["gun"][raw, alt] > 31),
        new_step=hidden & fresh & z["step"][raw, alt],
        turn_shooter=chosen == role,
        turn_other=chosen == alt,
        no_turn=chosen == 2,
    )
    for scope, m in masks.items():
        if not m.any():
            continue
        a = (chosen[m] == role[m]).astype(float)
        b = (chosen[m] == alt[m]).astype(float)
        rows.append(
            dict(
                task="audit",
                scope=scope,
                n=m.sum(),
                events=(a + b).sum(),
                old=b.sum(),
                correct=a.sum(),
                base=b.mean(),
                score=a.mean(),
                gain=(a - b).mean(),
                held=(y["hold"][m] == role[m]).sum(),
                first=(y["first"][m] == role[m]).sum(),
                late=(y["clean"][m] == role[m]).sum(),
                give=(y["give"][m] == role[m]).sum(),
                take=(y["take"][m] == role[m]).sum(),
                **stats(z["frame"].loc[m], a - b),
            )
        )
    # Realized alignment by +32. No later information defines a group.
    for actor, key in [(role, "source"), (alt, "other")]:
        for status, b in dict(
            all=quiet,
            face=quiet & z["facing"][raw, actor],
            stop=quiet & z["stopping"][raw, actor],
            unseen=quiet & ~z["now_clear"][raw, actor],
            neither=quiet & ~z["facing"].any(1),
        ).items():
            rows.append(
                dict(
                    task="post",
                    scope=status,
                    model=key,
                    n=b.sum(),
                    events=(y["first"][b] == actor[b]).sum(),
                    late=(y["late32"][b] == actor[b]).sum(),
                    give=(y["give"][b] == actor[b]).sum(),
                    take=(y["take"][b] == actor[b]).sum(),
                )
            )


def alerts(g, z, y, models, rows):
    q = z["q"]
    r = g["r"][q]
    t = g["tick"][q]
    actual = z["role"].argmax(1)

    def top(p):
        rank = np.lexsort((z["v"], -p, q))
        return rank[np.unique(q[rank], return_index=True)[1]]

    def first(ix):
        order = ix[np.lexsort((t[ix], r[ix]))]
        return order[np.unique(r[order], return_index=True)[1]]

    for task, keys in [
        ("turn", ("geometry", "cue")),
        ("first", ("geometry", "cue")),
        ("clean", ("role", "mixture")),
        ("first32", ("stale", "follow")),
        ("late32", ("stale", "follow", "timing")),
    ]:
        bank = models[task]
        late = task.endswith("32")
        common = np.maximum.reduce([bank[k][:, :2].max(1) for k in keys])
        levels = (0.2, 0.3, 0.4, 0.5) if task == "turn" else (0.1, 0.15, 0.2, 0.3)
        shared = top(common)
        for key in keys:
            score = bank[key][:, :2]
            pick = score.argmax(1)
            best = score.max(1)
            high = top(best)
            peak = np.zeros(r.max() + 1)
            np.maximum.at(peak, r[high], best[high])
            amount = np.sort(peak)[-100]
            methods = [("budget100", amount, first(high[best[high] >= amount]))]
            for level in levels:
                methods.append(("call", level, first(high[best[high] >= level])))
                chosen = first(shared[common[shared] >= level])
                lookup = np.zeros(q.max() + 1, int)
                lookup[q[high]] = high
                methods.append(("matched", level, lookup[q[chosen]]))
            for kind, level, idx in methods:
                if not len(idx):
                    continue
                right = idx[pick[idx] == y[task][idx]]
                lead = z["time"] if task == "turn" else z["first"]
                rows.append(
                    dict(
                        split="strict",
                        task=task + "_" + kind,
                        model=key,
                        cut=level,
                        n=len(idx),
                        events=len(right),
                        rate=len(right) / len(idx),
                        forecast=best[idx].mean(),
                        false=len(idx) - len(right),
                        shooter=(pick[right] == actual[right]).sum(),
                        held=(y["hold"][right] == pick[right]).sum(),
                        first=(y["first"][right] == pick[right]).sum(),
                        late=(y["late32" if late else "clean"][right] == pick[right]).sum(),
                        give=(y["give"][right] == pick[right]).sum(),
                        take=(y["take"][right] == pick[right]).sum(),
                        seconds=(lead[right].mean() - (32 if late else 0)) / 64 if len(right) else np.nan,
                    )
                )
            if key in keys[1:] and task in ("turn", "late32"):
                base = bank[keys[0]][:, :2]
                named = pick == actual
                same = pick == y[task]
                new = (base.argmax(1) != pick) & same
                for reason, criteria in [
                    ("correct", same & named),
                    ("alternate", same & ~named),
                    ("new", new),
                    ("miss", ~same),
                    ("reverse", ~same & (y[task] < 2)),
                ]:
                    valid = high[criteria[high] & (best[high] > 0)]
                    if not len(valid):
                        continue
                    k = valid[np.argmax(best[valid])]
                    f = z["frame"].iloc[k]
                    names = [g["i"][q[k]], g["j"][q[k]], z["v"][k], *z["pair"][k]]
                    print(
                        "example",
                        task,
                        key,
                        reason,
                        f.demo,
                        f["round"],
                        f.seconds,
                        r[k],
                        t[k],
                        *[slot(a) for a in names],
                        "pick",
                        pick[k],
                        "P",
                        round(best[k], 4),
                        round(base[k, pick[k]], 4),
                        "aim",
                        z["aim"][k].round(1),
                        "turn",
                        y["turn"][k],
                        z["time"][k],
                        "hit",
                        y["first"][k],
                        z["first"][k],
                        "lead",
                        z["lead"][k],
                        "give",
                        y["give"][k],
                        "clear",
                        z["clear"][k],
                        "step",
                        z["step"][k],
                        "gun",
                        z["gun"][k],
                        flush=True,
                    )


def main():
    g = load()
    scan(g)
    z = select(g)
    y = targets(g, z)
    x = features(g, z)
    now = update(g, z, x, y)
    rows = []
    diagnostics(g, z, y, rows)
    for split in g["folds"]:
        used, bank = refit(g, z, x, y, split)
        bank.update(refit_update(g, z, now, y, split))
        assess(z, used, y, bank, split, rows)
        if split == "strict":
            alerts(g, z, y, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "yarrowcue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()

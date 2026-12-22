"""Enstatite. First sampled helper exposure and initial shooter rotation.

Development only. At impact and every eight ticks through +32, require
the wounded player, shooter and teammate alive. Exclude prior Hedenbergite
switches and any teammate damage to the shooter through the reading.
Shooter aim is within 15 degrees of the victim and 6 to 55 degrees from
the helper, at least four degrees worse for the helper. Require no prior
estimated shooter-to-helper line from the first sample at injury minus 16.
Sight is a body ray with static geometry, smoke and estimated flash. It
cannot establish awareness or why someone turned.

Compare first openings with still-hidden readings where moving either
player 32 or 64 units sideways would open a ray. Reject hypothetical
eye paths crossing a wall. Repeated readings and overlapping injuries
are allowed. The propensity overlap check weights openings by one minus
the held probability of opening, and hidden controls by that probability.
This adjusts for measured context, angles, nearby geometry, movement,
and prior cue timing. It is not a causal contrast. Forecast intervals
resample series holding predictions fixed.

In the next four samples, Swing means the shooter rotates at least three
degrees toward the helper and farther from the victim compared with a
camera held at the reading's orientation at the same future positions.
Require all three alive and no allied damage to the attacker yet.
Track also beats a camera rotating to follow the victim's torso. Late
starts at +24 or +32. Pre tests an earlier turn over the prior eight
ticks. Visible and Held require a helper ray or both rays when turning.
Named, Ally, Dead predict helper damage, any allied damage to the shooter
and victim death through +64. Win is the wounded player's side.

Control omits the direct line. Ray adds it, Wrong borrows a live ally's
line where available, Frozen and Fixed hold the helper or shooter eight
ticks back. Next projects both players 16 and 32 ticks forward using
only recent motion, current smoke and clear eye paths. Back reverses
motion. Gate adds an early turn forecast to the probability of remaining
unresolved through +16 multiplied by the late forecast on that training
subset. Win prices use training outcomes and integrate forecast masses
over death, damage and turn. Alert thresholds retain the first crossing
in each round and scope. Lead measures seconds to successful outcomes.
"""

import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import diopsidevalue16 as d
import hedenbergitevalue16 as h
import numpy as np
import pandas as pd
from scipy.special import expit
from sight16 import clear

FILE = c.OUT / "enstatitevalue.csv"
DT = h.DT


def candidates(z, roles, vis, args, o, data):
    r, v, j, _, _, _ = roles
    a = vis["actual"]
    line = vis["vis"] > 0
    prior = np.zeros_like(line)
    prior[:, 1:] = np.maximum.accumulate(line[:, :-1], 1)
    live = vis["live"]
    ok = (
        live[r, :, j]
        & live[r, :, v]
        & (o["helper"][:, None] > DT)
        & (data["first"][:, None] > DT)
        & (DT >= 0)
        & (DT <= 32)
    )
    base = ok[:, :, None] & args["friends"][:, None] & live
    angle = a[r, :, v]
    potential = base & (angle[:, :, None] <= 15) & (a >= angle[:, :, None] + 4) & (a >= 6) & (a <= 55)
    state = potential & ~prior
    for key, x in [("base", base), ("potential", potential), ("primary", state)]:
        print(
            key, x.sum(), (x & line).sum(), (x & line & ~prior).sum(), (x & line & ~prior & line[r, :, v, None]).sum()
        )
    row, k, b = np.nonzero(state)
    assert np.array_equal(DT[k + 4], DT[k] + 32)
    return row, k, b


def angles(src, x, face):
    origin = h.eye(src)
    head = h.eye(x)
    chest = x[..., :3].copy()
    chest[..., 2] += 45 - 14 * x[..., 11]
    return np.minimum(h.angle(face, c.unit(head - origin)), h.angle(face, c.unit(chest - origin)))


def outcomes(z, roles, vis, o, cue, sample):
    a, k, b = sample
    v = roles[1][a]
    when = DT[k]
    index = k[:, None] + np.arange(1, 5)
    dt = DT[index]
    fixed = vis["facing"][a, k]
    actual = vis["facing"][a[:, None], index]
    source = vis["source"][a[:, None], index]

    def test(person):
        t = vis["pos"][a[:, None], index, person[:, None]]
        current = angles(source, t, actual)
        frozen = angles(source, t, fixed[:, None])
        base = vis["pos"][a, k, person]
        start = vis["source"][a, k]
        fixed_gain = angles(start, base, fixed)[:, None] - angles(start[:, None], base[:, None], actual)
        return frozen - current, fixed_gain, current

    gain, static, error = test(b)
    follow, still, err = test(v)
    turn = h.angle(fixed[:, None], actual)
    live = vis["live"]
    alive = live[a[:, None], index, v[:, None]] & live[a[:, None], index, b[:, None]] & (source[:, :, 5] > 0)
    open_ = vis["vis"][a[:, None], index, b[:, None]] > 0
    victim = vis["vis"][a[:, None], index, v[:, None]] > 0
    eligible = alive & (dt < o["helper"][a, None])
    motion = (gain >= 3) & (turn >= 3)
    targeted = motion & (follow < 0) & eligible

    def first(mask):
        return np.where(mask, dt, 999).min(1)

    onset = first(targeted)

    # A camera tracking the original torso bearing is an alternative
    # to freezing the shooter's orientation as both players move.
    def direction(src, target):
        x = target[..., :3].copy()
        x[..., 2] += 45 - 14 * target[..., 11]
        return c.unit(x - h.eye(src))

    old = direction(vis["source"][a, k], vis["pos"][a, k, v])
    new = direction(source, vis["pos"][a[:, None], index, v[:, None]])
    axis = np.cross(old[:, None], new)
    delta = np.cross(axis, fixed[:, None])
    track = (
        fixed[:, None] + delta + np.cross(axis, delta) / (1 + (old[:, None] * new).sum(2, keepdims=True)).clip(0.0001)
    )
    tracking = angles(source, vis["pos"][a[:, None], index, b[:, None]], c.unit(track)) - error
    adjusted = first(targeted & (tracking >= 3))
    strict = first(targeted & (follow <= -2) & (gain >= 5))
    opposing = first((gain <= -3) & (turn >= 3) & eligible)
    swing = onset < 999
    response = first(targeted & open_)
    through = first(targeted & open_ & victim)
    short = swing & (onset <= when + 16)
    control = (opposing < 999) & (opposing <= when + 16)
    measure = np.minimum(onset, 999)
    harmed = cue["harm"][a, b]
    victim_death = o["victim"][a]
    y = dict(
        track=adjusted < 999,
        swing=swing,
        strict=strict < 999,
        early=short,
        late=swing & ~short,
        single=swing & (onset < opposing),
        opposite=opposing < 999,
        away=control,
        still=first(eligible & (static >= 3) & (still < 0)) < 999,
        visible=response < 999,
        held=through < 999,
        quiet=swing & (onset < o["self"][a]),
        shot=swing & (cue["shot"][a, b] < onset),
        front=first(targeted & (error <= 8) & (err >= error + 3) & open_) < 999,
        hurt=swing & (harmed >= measure) & (harmed <= when + 64),
        dead=victim_death <= when + 64,
        ally=o["helper"][a] <= when + 64,
        win=z["win"][a] == (v < 5),
        escape=swing & (victim_death > when + 64),
    )
    return y, dict(
        onset=onset,
        opposing=opposing,
        gain=gain,
        turn=turn,
        err=err,
        error=error,
        victim=victim,
        helper=open_,
        strict=strict,
        eligible=eligible,
        valid=alive,
    )


def margin(z, frame, vis, sample, opened, args):
    a, k, b = sample
    source = vis["source"][a, k]
    helper = vis["pos"][a, k, b]
    old_source = vis["source"][a, k - 1]
    old_helper = vis["pos"][a, k - 1, b]
    current = frame.iloc[a].reset_index(drop=True)
    current["seconds"] = z["sec"][a] + DT[k] / 64
    smoke = h.clouds(current)
    peer = args["alternative"][a, b]
    drift = vis["pos"][a, k, peer, :3] - vis["pos"][a, k - 1, peer, :3]
    n = len(a)
    rays = np.zeros((n, 25), bool)
    valid = np.ones_like(rays)
    for name, ix in current.groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, triangles)
        p = source[ix]
        q = helper[ix]
        delta = q[:, :3] - p[:, :3]
        lateral = c.unit(np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(len(ix))]))
        probes = [(p, q), (p, old_helper[ix]), (old_source[ix], q)]
        for who in (0, 1):
            for units in (-32, 32, -64, 64):
                pair = [p, q]
                x = pair[who]
                moved = x.copy()
                moved[:, :3] += units * lateral
                valid[ix, len(probes)] = clear(scene, h.eye(x), h.eye(moved))
                pair[who] = moved
                probes.append(pair)

        def project(x, prior, scale, scene=scene):
            wanted = x.copy()
            wanted[:, :3] += scale * (x[:, :3] - prior[:, :3])
            good = clear(scene, h.eye(x), h.eye(wanted))
            return np.where(good[:, None], wanted, x)

        for scale in (2, 4, -2, -4):
            left = project(p, old_source[ix], scale)
            right = project(q, old_helper[ix], scale)
            probes.extend([(left, right), (p, right), (left, q)])
        surrogate = q.copy()
        surrogate[:, :3] -= drift[ix]
        for scale in (2, 4):
            probes.append((project(p, old_source[ix], scale), project(q, surrogate, scale)))
        for m, (left, right) in enumerate(probes):
            body = right[:, :3].copy()
            body[:, 2] += 45 - 14 * right[:, 11]
            rays[ix, m] = h.cast(scene, left, right).any(1) & ~h.obscured(smoke, ix, h.eye(left), body)
        del mesh, scene, triangles
    assert (opened <= rays[:, 0]).all()
    flash = np.zeros(n, bool)
    for step in DT:
        prior = vis["source"][a, np.searchsorted(DT, step), 14]
        flash |= (step < DT[k]) & (prior != source[:, 14]) & (source[:, 14] > (DT[k] - step) / 64)
    np.testing.assert_array_equal(opened, rays[:, 0] & ~flash)
    existing = valid[:, 3:11]
    open_count = (existing & rays[:, 3:11]).sum(1)
    blocked = (existing & ~rays[:, 3:11]).sum(1)
    close = (open_count > 0) & ~flash
    edge = np.where(opened, blocked > 0, close)
    narrow = (rays[:, [3, 4, 7, 8]] & valid[:, [3, 4, 7, 8]]).any(1) & ~flash
    print("probes", opened.sum(), edge.sum(), (opened & edge).sum(), close.sum(), narrow.sum(), flash.sum())
    return dict(
        project=rays[:, 11:].astype(float) * (~flash[:, None]),
        edge=edge,
        nearby=close | opened,
        thin=narrow | opened,
        flash=flash,
        from_helper=~rays[:, 1],
        from_source=~rays[:, 2],
        share=open_count / existing.sum(1).clip(1),
        valid=existing.mean(1),
        old=~rays[:, 1] & ~rays[:, 2],
    )


def extract(z, roles, vis, cue, args, series, sample, margin, opened, held):
    a, k, b = sample
    v, j = roles[1][a], roles[2][a]
    now = DT[k]
    p = vis["source"][a, k]
    q = vis["pos"][a, k, b]
    u = vis["pos"][a, k, v]
    prev = vis["source"][a, k - 1]
    qb = vis["pos"][a, k - 1, b]
    ub = vis["pos"][a, k - 1, v]
    actual = vis["actual"]
    eye = h.eye
    yaw = actual[a, k, b]
    err = actual[a, k, v]
    d_h = c.norm(eye(q) - eye(p))
    d_v = c.norm(eye(u) - eye(p))
    d_pair = c.norm(eye(u) - eye(q))
    near = np.exp(-d_h / 800)
    align = np.exp(-yaw / 18)
    lock = np.exp(-err / 8)
    fan = np.exp(-angles(q, p, h.face(q)) / 20)
    victim = np.exp(-angles(u, p, h.face(u)) / 15)
    fast = np.exp(-(now - cue["allshot"][a, k, b]) / 16)
    muted = np.exp(-(now - cue["allstep"][a, k, b]) / 16)
    fire = np.exp(-(now - cue["allshot"][a, k, j]) / 16)
    peer = args["alternative"][a, b]
    direction = c.unit(eye(q) - eye(p))
    p_move = (p[:, :3] - prev[:, :3]) / 30
    q_move = (q[:, :3] - qb[:, :3]) / 30
    v_move = (u[:, :3] - ub[:, :3]) / 30
    speed = c.norm(q_move).clip(0, 2)
    side = c.norm(np.cross(q_move, direction)).clip(0, 2)
    close = (direction * (p_move - q_move)).sum(1).clip(-2, 2)
    advance = angles(p, q, h.face(prev)) - yaw
    v_adv = angles(p, u, h.face(prev)) - err
    prior = angles(p, q, h.face(vis["source"][a, k - 2])) - yaw
    rising = (advance >= 3) & (v_adv < 0)
    weight = np.exp(-(series["wait"][a, j] - now).clip(min=0) / 10)
    first = np.exp(-(series["wait"][a, b] - now).clip(min=0) / 10)
    crew = vis["live"][a, k]
    own = (np.arange(10) // 5 == v[:, None] // 5) & crew
    other = crew & ~own
    hp = vis["pos"][a, k, :, 5] / 100
    game = np.column_stack(
        [
            own.sum(1),
            other.sum(1),
            (hp * own).sum(1),
            (hp * other).sum(1),
            v < 5,
            p[:, 5] / 100,
            q[:, 5] / 100,
            u[:, 5] / 100,
            (own * vis["pos"][a, k, :, 7]).sum(1) / 4500,
            (other * vis["pos"][a, k, :, 7]).sum(1) / 4500,
            z["sec"][a] / 100,
            now / 32,
            now == 0,
        ]
    )
    geo = np.column_stack(
        [
            near,
            d_h.clip(0, 2000) / 1000,
            np.exp(-d_v / 700),
            np.exp(-d_pair / 500),
            yaw / 55,
            err / 15,
            align,
            lock,
            held,
            fan,
            victim,
            near * fan,
            weight,
            first,
            fire,
            fire * near,
            u[:, 8] <= 2,
        ]
    )
    move = np.column_stack(
        [
            speed,
            c.norm(p_move).clip(0, 2),
            c.norm(v_move).clip(0, 2),
            side,
            close,
            advance.clip(-15, 15) / 10,
            prior.clip(-15, 15) / 10,
            v_adv.clip(-15, 15) / 10,
            rising,
            advance < 0,
            np.abs(advance).clip(0, 10) / 10,
        ]
    )
    edge = np.column_stack([margin["share"], margin["valid"]])
    sound = np.column_stack([fast, muted, fast * near, fast * fan, muted * near])
    base = np.column_stack([game, geo, move, edge, sound])

    def details(state):
        return np.column_stack(
            [
                state,
                state * near,
                state * fast,
                state * muted,
                state * fan,
                state * align,
                state * held,
                state * speed,
                state * close,
            ]
        )

    line = details(opened)
    wrong = details(vis["vis"][a, k, peer] > 0)
    frozen = details(~margin["from_helper"] & ~margin["flash"])
    other_motion = details(~margin["from_source"] & ~margin["flash"])

    def add(x, y):
        return np.arange(x.shape[1], x.shape[1] + y.shape[1])

    keys = dict(
        plain=np.arange(game.shape[1] + geo.shape[1]),
        coast=np.arange(base.shape[1] - sound.shape[1]),
        control=np.arange(base.shape[1]),
    )
    x = base
    for key, extra in (("ray", line), ("wrong", wrong), ("frozen", frozen), ("fixed", other_motion)):
        columns = add(x, extra)
        keys[key] = np.r_[keys["control"], columns]
        if key == "ray":
            keys["simple"] = np.r_[keys["control"], columns[0]]
            keys["mute"] = np.r_[keys["coast"], columns[[0, 1, 4, 5, 6, 7, 8]]]
        x = np.column_stack([x, extra])

    def process(view):
        fast_ray, slow_ray = view[:, 0], view[:, 3]
        peak = np.maximum(fast_ray, slow_ray)
        return np.column_stack(
            [
                fast_ray,
                slow_ray,
                peak * opened,
                peak * fan,
                peak * near,
                peak * fast,
                peak * muted,
                peak * speed,
                peak * close,
            ]
        )

    for key, view in [
        ("next", margin["project"][:, :6]),
        ("back", margin["project"][:, 6:]),
        ("helper", margin["project"][:, 1:7]),
        ("shooter", margin["project"][:, 2:8]),
        ("donor", margin["project"][:, [12, 12, 12, 13]]),
    ]:
        extra = process(view)
        keys[key] = np.r_[keys["ray"], add(x, extra)]
        x = np.column_stack([x, extra])
    return (
        x,
        keys,
        dict(
            near=near,
            yaw=yaw,
            err=err,
            prior=prior,
            advance=advance,
            rising=rising,
            held=held,
            fast=fast,
            muted=muted,
            peer=peer,
            firing=fast > 0.35,
            voice=muted > 0.35,
            drift=(v_adv < 0),
            stable=np.abs(advance) < 3,
        ),
    )


def gather():
    frame_all, z, frame, roles, vis, cue, hy, data, info, series, args, o, f, masks = h.gather()
    sample = candidates(z, roles, vis, args, o, data)
    a, k, b = sample
    y, labels = outcomes(z, roles, vis, o, cue, sample)
    opened = vis["vis"][a, k, b] > 0
    held = vis["vis"][a, k, roles[1][a]] > 0
    for name, sub in [("all", np.ones(len(a), bool)), ("held", held), ("post", k > h.NOW), ("early", k == h.NOW)]:
        print("exposed", name, (opened & sub).sum(), {key: w[opened & sub].sum().item() for key, w in y.items()})
        print(
            "hidden",
            name,
            (~opened & sub).sum(),
            {key: round(float(w[~opened & sub].mean()), 4) for key, w in y.items()},
        )
    return frame_all, z, frame, roles, vis, cue, data, series, args, o, sample, y, labels, opened, held


def prices(cv, x, out, raw):
    base = x[:, :13]
    state = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    state = np.c_[state, state[:, 0] * state[:, 1]]
    order = out["dead"].astype(int) + 2 * out["ally"] + 4 * out["swing"]
    observed = state[order]
    win = out["win"]
    weights = {}
    for model in ("ray", "control", "wrong", "next"):
        dead = raw["dead"][model]
        hit = raw["ally"][model]
        both = raw["both"][model].clip(np.maximum(0, dead + hit - 1), np.minimum(dead, hit))
        common = np.column_stack([1 - dead - hit + both, dead - both, hit - both, both])
        turn = np.minimum(common, np.column_stack([raw["cell" + str(t)][model] for t in range(4)]))
        weights[model] = np.column_stack([common - turn, turn])
        assert weights[model].min() > -1e-8
        np.testing.assert_allclose(weights[model].sum(1), 1)
    for train, test in zip(*cv, strict=True):
        if not test.any():
            continue
        for key, used in [("compact", []), ("death", [0]), ("damage", [0, 1, 3]), ("motion", [0, 1, 2, 3])]:
            mat = np.column_stack([base, observed[:, used]])
            active = mat[train]
            mu = active.mean(0)
            sd = active.std(0).clip(0.2)
            coef = d.logistic(np.c_[np.ones(train.sum()), (active - mu) / sd], win[train].astype(float), 40)
            beta = coef[1:] / sd
            score = coef[0] - mu @ beta + base[test] @ beta[: base.shape[1]]
            conditional = expit(score[:, None] + (state[:, used] @ beta[base.shape[1] :])[None])
            for tag, w in weights.items():
                if key != "motion" and tag != "ray" and not (key == "damage" and tag == "next"):
                    continue
                label = key if tag == "ray" else key + "_" + tag
                if label not in raw["win"]:
                    raw["win"][label] = np.zeros(len(win))
                raw["win"][label][test] = (w[test] * conditional).sum(1)


def law(cv, x, keys, y):
    order = y["dead"].astype(int) + 2 * y["ally"]
    truth = dict(y, both=y["dead"] & y["ally"])
    truth.update({"cell" + str(t): (order == t) & y["swing"] for t in range(4)})
    r = np.arange(len(x))
    bank = ar.fit(x, keys, np.column_stack(list(truth.values())), cv, r)
    raw = {tag: {key: p[:, i] for key, p in bank.items()} for i, tag in enumerate(truth)}
    unresolved = y["risk"]
    assert (y["late"] <= unresolved).all()
    cond = ar.fit(x, keys, y["late"][:, None], (cv[0] & unresolved, cv[1]), r)
    for key, p in cond.items():
        early = raw["early"][key]
        odds = raw["risk"][key].clip(0, 1 - early)
        raw["swing"]["gate_" + key] = early + odds * p[:, 0]
    prices(cv, x, truth, raw)
    return raw


def propensity(x, cv, opened):
    p = np.zeros(len(x))
    for train, test in zip(*cv, strict=True):
        if not test.any():
            continue
        a = x[train]
        mu = a.mean(0)
        sd = a.std(0).clip(0.1)
        coef = d.logistic(np.c_[np.ones(train.sum()), (a - mu) / sd], opened[train].astype(float), 18)
        p[test] = expit(coef[0] + ((x[test] - mu) / sd) @ coef[1:])
    assert ((p > 0) & (p < 1)).all()
    return p


def contrast(rows, frame, y, w, m, model, tag):
    q, n = pd.factorize(frame.series)
    a = np.bincount(q, m * w, minlength=len(n))
    b = np.bincount(q, (~m) * w, minlength=len(n))
    if min(a.sum(), b.sum()) == 0:
        return
    targets = (
        "track",
        "swing",
        "strict",
        "single",
        "early",
        "late",
        "opposite",
        "still",
        "visible",
        "held",
        "front",
        "quiet",
        "escape",
        "dead",
        "ally",
        "named",
        "win",
        "pre",
    )
    mat = np.column_stack([y[t] for t in targets])
    act = np.zeros((len(n), len(targets)))
    ctl = np.zeros_like(act)
    np.add.at(act, q, mat * (w * m)[:, None])
    np.add.at(ctl, q, mat * (w * ~m)[:, None])
    u = act.sum(0) / a.sum()
    v = ctl.sum(0) / b.sum()
    table = np.random.default_rng(16).multinomial(len(n), np.full(len(n), 1 / len(n)), size=10000)
    A = table @ a
    B = table @ b
    ok = (A > 0) & (B > 0)
    boot = (table[ok] @ act) / A[ok, None] - (table[ok] @ ctl) / B[ok, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    for i, t in enumerate(targets):
        rows.append(
            dict(
                split="contrast",
                scope=tag,
                task=t,
                model=model,
                n=m.sum(),
                controls=(~m).sum(),
                score=u[i],
                base=v[i],
                gain=u[i] - v[i],
                series_low=lo[i],
                series_high=hi[i],
                series_n=len(n),
                exposed_eff=a.sum() ** 2 / np.sum((w * m) ** 2),
                unseen_eff=b.sum() ** 2 / np.sum((w * ~m) ** 2),
            )
        )


def audit(rows, frame, z, mask, y, p, opened, w):
    for tag, m in mask.items():
        if m.sum() < 20:
            continue
        obs = frame.iloc[m]
        tests = {key: v[m] for key, v in y.items()}
        for group in ("track", "late", "named", "swing", "visible", "held", "ally", "dead", "win"):
            target = tests[group]
            interval = c.intervals(obs, np.ones(m.sum()), target[:, None]) if obs.series.nunique() > 1 else None
            rows.append(
                dict(
                    split="observed",
                    scope=tag,
                    task=group,
                    model="incidence",
                    n=m.sum(),
                    rounds=len(np.unique(z[m])),
                    positive=target.sum(),
                    observed=target.mean(),
                    forecast=p[group]["ray"][m].mean(),
                    series_low=interval["series_low"][0] if interval else None,
                    series_high=interval["series_high"][0] if interval else None,
                )
            )
    for key in ("all", "held", "post", "thin", "edge", "first", "equal", "stable", "silent"):
        use = mask[key]
        if min((opened & use).sum(), (~opened & use).sum()) < 20:
            continue
        part = {j: v[use] for j, v in y.items()}
        for label, weight in w.items():
            contrast(rows, frame.iloc[use], part, weight[use], opened[use], label, key)
        for task in ("swing", "ally", "dead", "win"):
            if key != "all":
                continue
            t = y[task]
            ci = c.intervals(
                frame.iloc[use & opened],
                np.ones((use & opened).sum()),
                (t[use & opened] - p[task]["control"][use & opened])[:, None],
            )
            rows.append(
                dict(
                    split="residual",
                    scope=key,
                    task=task,
                    model="control",
                    n=(use & opened).sum(),
                    forecast=p[task]["control"][use & opened].mean(),
                    observed=t[use & opened].mean(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )


def examples(rows, z, frame, roles, sample, labels, summary, y, ix, pick, raw, cue, o, vis):
    a, k, b = (q[ix] for q in sample)
    v, j = roles[1][a], roles[2][a]
    t = DT[k]
    hit = o["h"][a, b]
    onset = labels["onset"][ix]
    moved = summary["advance"][ix]
    for key, signal in (
        ("named", "next"),
        ("named", "ray"),
        ("swing", "gate_ray"),
        ("swing", "next"),
        ("ally", "next"),
    ):
        target = y[key]
        p = raw[key][signal]
        times = hit if key == "named" else o["helper"][a] if key == "ally" else onset
        for scope, m in [("all", np.ones(len(ix), bool)), ("open", pick), ("blocked", ~pick)]:
            for cut in (0.10, 0.15, 0.20, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7):
                take = np.flatnonzero(m & (p >= cut))
                chosen = take[np.unique(z["r"][a[take]], return_index=True)[1]]
                if len(chosen) < 20:
                    continue
                success = target[chosen]
                lag = (times - t)[chosen[success]]
                assert ((lag > 0) & (lag <= 64)).all()
                ci = c.intervals(frame.iloc[chosen], np.ones(len(chosen)), success[:, None])
                rows.append(
                    dict(
                        split="alert",
                        scope=scope,
                        task=key,
                        model=signal,
                        n=len(chosen),
                        positive=success.sum(),
                        rounds=len(np.unique(z["r"][a[m]])),
                        observed=success.mean(),
                        forecast=p[chosen].mean(),
                        miss=(~success).sum(),
                        cut=cut,
                        lead=np.median(lag) / 64 if len(lag) else None,
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                    )
                )
    for name, m in [
        ("open", pick),
        ("delayed", pick & y["track"] & y["late"] & y["held"]),
        ("shift", pick & y["track"] & y["late"]),
        ("named", pick & y["named"]),
        ("blocked", ~pick & y["named"]),
        ("false", pick & ~y["named"]),
    ]:
        if not m.any():
            continue
        score = raw["named"]["next"]
        i = np.flatnonzero(m)[score[m].argmax()]
        row = frame.iloc[i]
        r = a[i]
        delay = onset[i] - t[i]
        q = (delay // 8 - 1) if delay <= 32 else 0
        print(
            "case",
            name,
            row.pair,
            row["map"],
            row["round"],
            z["tick"][r],
            t[i],
            "A V H",
            j[i],
            v[i],
            b[i],
            "prior",
            round(moved[i], 2),
            "onset",
            onset[i],
            "gain",
            round(labels["gain"][ix[i], q], 2),
            "see",
            bool(vis["vis"][r, k[i], v[i]]),
            "both",
            bool(y["held"][i]),
            "hit",
            hit[i],
            "shot",
            cue["shot"][r, b[i]],
            "died",
            o["victim"][r],
            "win",
            bool(y["win"][i]),
            "p",
            round(raw["named"]["ray"][i], 4),
            round(score[i], 4),
        )


def research(
    frame_all, z, frame, roles, vis, cue, args, o, sample, y, labels, opened, held, edge, x, keys, summary, full
):
    rows = []
    a, k, b = sample
    keep = edge["nearby"]
    ix = np.flatnonzero(keep)
    assert (opened <= keep).all()
    y["pre"] = summary["rising"]
    y["risk"] = labels["eligible"][:, 1] & ~y["early"]
    y["named"] = o["h"][a, b] <= DT[k] + 64
    risk = {key: v[ix] for key, v in y.items()}
    xx = x[ix]
    pick = opened[ix]
    sub = frame.iloc[a[ix]]
    rounds = z["r"][a[ix]]
    first = np.zeros(len(rounds), bool)
    first[np.unique(rounds, return_index=True)[1]] = True
    alive = vis["live"][a, k]
    equal = alive[:, :5].sum(1) == alive[:, 5:].sum(1)
    masks = dict(
        all=np.ones(len(ix), bool),
        held=held[ix],
        post=k[ix] > h.NOW,
        edge=edge["edge"][ix],
        thin=edge["thin"][ix],
        first=first,
        equal=equal[ix],
        stable=summary["stable"][ix],
        silent=~(summary["firing"][ix] | summary["voice"][ix]),
        open=pick,
        hidden=~pick,
        moved=pick & edge["from_helper"][ix],
        stationary=pick & ~edge["from_helper"][ix],
        shot=pick & summary["firing"][ix],
        step=pick & summary["voice"][ix],
        live=pick & held[ix],
        released=pick & ~held[ix],
        rotation=pick & risk["swing"],
        none=pick & ~risk["swing"],
    )
    print("sets", {k: w.sum().item() for k, w in masks.items()})
    for split, cv in ar.groups(frame_all, dict(r=rounds, frame=sub)):
        raw = law(cv, xx, keys, risk)
        if split == "strict":
            q = propensity(xx[:, keys["control"]], cv, pick)
            w = np.where(pick, 1 - q, q)
            examples(rows, z, sub, roles, sample, labels, summary, risk, ix, pick, raw, cue, o, vis)
            audit(rows, sub, rounds, masks, risk, raw, pick, dict(raw=np.ones_like(q), overlap=w))
        for tag in (
            "track",
            "swing",
            "visible",
            "held",
            "early",
            "late",
            "strict",
            "opposite",
            "dead",
            "named",
            "ally",
            "win",
        ):
            p = raw[tag]
            goal = {
                "swing": ["ray", "gate_ray"],
                "win": ["motion", "motion_next", "ray"],
                "named": ["next", "ray"],
                "ally": ["next", "ray"],
            }.get(tag, ["ray"])
            c.assess(rows, dict(r=rounds), sub, split, tag, risk[tag], p, goal)
            if split == "strict":
                print("score", tag, {key: round(float(np.mean((pred - risk[tag]) ** 2)), 6) for key, pred in p.items()})
                if tag in ("swing", "named", "dead", "ally", "win", "visible"):
                    c.assess(
                        rows,
                        dict(r=rounds[pick]),
                        sub.iloc[pick],
                        split,
                        tag + "_open",
                        risk[tag][pick],
                        {key: v[pick] for key, v in p.items()},
                        goal,
                    )
        if not full:
            break
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


def main(full=False):
    start = time.monotonic()
    frame_all, z, frame, roles, vis, cue, data, series, args, o, sample, y, labels, opened, held = gather()
    edge = margin(z, frame, vis, sample, opened, args)
    x, keys, summary = extract(z, roles, vis, cue, args, series, sample, edge, opened, held)
    print("x", x.shape)
    research(
        frame_all, z, frame, roles, vis, cue, args, o, sample, y, labels, opened, held, edge, x, keys, summary, full
    )
    print("time", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    main(True)

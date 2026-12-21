"""Do named firearm trades last? Development-only Cedar landmark study.

Use all Cedar helper rows. The decision is the first 8-tick frame
strictly after a teammate's death with killer still alive. Require the
named helper to kill the killer by firearm within 128 ticks of that
death and live through the kill tick. Hold means a trade and surviving
through that original deadline. Paid means a trade and dying by then.
Durable and Back instead follow the trader for a further 128 ticks from
the trade. Durable requires no death. Back requires being killed by an
opposing firearm user who lives through their shot. Other deaths can
occur. Truncate all events at round end and check full observation and
opponent availability retrospectively. Convert is trading and winning
the round. Late requires >32 ticks from decision to trade. Bonus and
Clean describe outgoing gun HP before incoming or no injury and survival.

All models use Cedar's current and prior personal, public and shared
friendly state, including estimated screen contacts, never unseen enemy
identities or locations. Additional contact probes use only estimated
previously visible positions frozen in space. No claim of actual
perception, audible intensity, communication, intent or causal effect.

Direct uses held ridge on all candidates. Product models keep Cedar's
held trade scores and multiply by probabilities given a successful
trade, trained only on realized trades in the corresponding training
fold. Display uses Compact, enforcing nesting of survival variants.
Frequency uses the training marginal among traders. Roster includes
public counts, team totals, side, plant flag and prior contact flag.
Status adds resources and firing, Posture adds movement, line, sight
and spacing. Conditional tests among held traders explicitly differ
from all-candidate forecasts. Joint sums Brier across named roles and
none. All refits hold out teams, event and map. Positive gains indicate
lower Brier. Series bootstrap intervals hold fits and matches fixed.

Step uses unmatched player_sound steps in last eight ticks, including
the decision tick. Rebuild positions at emission by interpolation only
through the decision. Exclude self. Mark bins with an in-range step and
no friendly one. Step uses 1100 units. Close and Wide explore 700 and
1500. Prior and Older are preceding bins. Peer substitutes a cyclic
living teammate or self when alone. Shared is team pulse presence.
Source checks use hidden identity for retrospective attribution only.
Zero can mean missing messages. Covered requires demo channel evidence.

Step diagnostics require at least two living opponents at decision.
Eligible and Discordant include candidates whether they trade or not.
Discordant compares helper means within deaths differing in cue status.
Matched compares traders without replacement across different rounds
within map and side, Euclidean caliper 1.9 on scaled health, counts,
spacing, motion, sight, activity and held trade and win estimates.
Omit gives minimum and maximum descriptive gap over single omissions.
Multiple exploratory cuts are not independent confirmation.

Alert and Step_first select earliest threshold crossing per round then
largest score. For Alert, A counts hits, B mean estimate, Gain observed
minus estimated, lead median seconds to trade on successes, Half and
Second count hits with >32 and >64 ticks warning. For group contrasts
A and B give group means, gain their difference. Local Exit and After
are delays from decision and from trade respectively, absent 999.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from cedarview16 import closest, events, first, grouped, prepare
from exactbridge16 import partners
from history16 import OUT
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso


def outcomes(d, z, t, initial):
    ev, fall, killer, gun = events(d, z)
    r, i, clock, death, trade, wait, won = (t[k] for k in ("r", "i", "clock", "death", "trade", "wait", "win"))
    last = death + 128
    when = clock + wait
    died = fall[r, i]
    early = trade & (wait <= 32)
    late = trade & (wait > 32)
    assert np.all(died[trade] > when[trade])
    np.testing.assert_array_equal(t["dead"], died <= last)
    np.testing.assert_array_equal(trade, initial["trade"])
    paid = trade & (died <= last)
    hold = trade & ~paid
    durable = trade & (died > when + 128)
    by = killer[r, i]
    back = trade & ~durable & gun[r, i] & (by >= 0) & (by // 5 != i // 5)
    # Opposing killer must remain alive through that kill.
    back &= fall[r, by] > died
    end = t["tick"] + z["remaining"][t["e"]]
    exit_tick = np.where((died <= last) | (trade & (died <= when + 128)), died - clock, 999)
    death_delay = np.where(trade & ~durable, died - when, 999)
    # Retrospective support. Could anyone have retaliated by public
    # roster immediately after the trade? Never passed to any fit.
    live = fall[r] > when[:, None]
    team = i[:, None] // 5 == np.arange(10) // 5
    enemies = (live & ~team).sum(1)
    friends = (live & team).sum(1)
    assert np.all(enemies[back] > 0)
    # Damage after the trade, including when nobody dies.
    hurt = (
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 6] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    )
    hits = ev[hurt]
    shot = ev[(ev[:, 5] == 2) & (ev[:, 4] == 1) & (ev[:, 2] >= 0)]
    q = np.flatnonzero(trade)
    loss = np.full(len(i), 999)
    plus = np.full(len(i), 999)
    next_shot = np.full(len(i), 999)
    for idx in q:
        h, b = np.searchsorted(hits[:, 0], [r[idx], r[idx] + 1])
        tick = hits[h:b, 1] - when[idx]
        valid = (tick > 0) & (tick <= 128)
        loss[idx] = tick[valid & (hits[h:b, 3] == i[idx])].min(initial=999)
        plus[idx] = tick[valid & (hits[h:b, 2] == i[idx])].min(initial=999)
        h, b = np.searchsorted(shot[:, 0], [r[idx], r[idx] + 1])
        tick = shot[h:b, 1] - when[idx]
        next_shot[idx] = tick[(tick > 0) & (tick <= 128) & (shot[h:b, 2] == i[idx])].min(initial=999)
    meta = dict(
        exit=exit_tick,
        after=death_delay,
        after_hurt=loss,
        after_deal=plus,
        after_shot=next_shot,
        full_clock=end >= last,
        full_trade=trade & (end >= when + 128),
        opponents_after=np.where(trade, enemies, -1),
        friends_after=np.where(trade, friends, -1),
    )
    labels = dict(
        hold=hold,
        paid=paid,
        durable=durable,
        back=back,
        convert=trade & won,
        late_hold=late & hold,
        late_durable=late & durable,
        early_hold=early & hold,
        bonus=trade & (plus < loss) & (plus < 999),
        clean=durable & (loss == 999),
        early_back=back & (death_delay <= 32),
    )
    return labels, meta


def context():
    d, index, raw, x, forms, a, initial, _ = prepare()
    t = dict(np.load(OUT / "cedarview-local.npz"))
    for key, v in raw.items():
        np.testing.assert_array_equal(t[key], v)
    z = read()
    labels, meta = outcomes(d, z, t, initial)
    return d, index, t, x, forms, a, z, labels, meta


def contacts(d, z, t, a):
    e = t["e"]
    age = t["age"]
    r, i, j = (t[k] for k in ("r", "i", "j"))
    g = np.arange(len(a))
    first_index = np.searchsorted(a, np.arange(a[-1] + 1))
    ep = e[first_index]
    f = age[first_index]
    with np.load(OUT / "cedarview-view-local.npz") as c:
        np.testing.assert_array_equal(c["e"], ep)
        vis = c["vis"]
    b = np.arange(len(ep))
    victim = j[first_index]
    dt = t["death"][first_index] - t["tick"][first_index]
    offsets = np.stack([f - 16, f - 8, f, np.where(dt == 0, -1, f - 8)], axis=1)
    poses = z["x"][ep[:, None], z["off"].searchsorted(offsets)]
    primary, contact, _ = closest(poses[:, 3], vis[b, 3, victim], victim)
    np.testing.assert_array_equal(primary[a] >= 0, t["known"])
    good = t["known"]
    np.testing.assert_allclose(torso(contact)[a][good], t["anchor"][good])
    # Anonymous set of additional positions available through each
    # potentially observed friendly contact. Favor current over history.
    own = victim[:, None] // 5 == np.arange(10) // 5
    current = (vis[:, 2] & own[:, :, None]).any(1)
    earlier = (vis[:, 1] & own[:, :, None]).any(1)
    by_j = vis[b, 3, victim]
    available = (current | earlier | by_j) & (poses[:, 2, :, 5] > 0) & (primary[:, None] != np.arange(10))
    row, slot = np.where(available)
    k = np.where(current[row, slot], 2, np.where(by_j[row, slot], 3, 1))
    observed = poses[row, k, slot]
    count = np.bincount(row, minlength=len(ep))
    start = np.searchsorted(row, a)
    n = np.repeat(g, count[a])
    pack = np.arange(len(n)) + np.repeat(start - np.cumsum(count[a]) + count[a], count[a])
    # Only observed poses indexed. The source of the death is never used.
    point = torso(observed)[pack]
    head = eye(observed)[pack]
    now = poses[a, 2, i]
    prev = poses[a, 1, i]
    old = poses[a, 0, i]
    front = eye(now)
    delta = front - eye(prev)
    lag = eye(prev) - eye(old)
    peer = np.where(a == np.roll(a, -1), g + 1, first_index[a])
    loc = [front, eye(prev)]
    for step in (delta, -delta, lag, delta[peer]):
        diff = step.copy()
        diff[:, 2] = 0
        loc.extend([front + diff, front + 2 * diff, front + 4 * diff])
    source = np.stack(loc, axis=1)
    path = OUT / "aspenview-lines-local.npz"
    if path.exists():
        with np.load(path) as q:
            for key, arr in dict(n=n, pack=pack, point=point, head=head).items():
                np.testing.assert_array_equal(q[key], arr)
            lines = q["lines"]
    else:
        lines = np.zeros((len(n), len(loc)), bool)
        for name, idx in d.iloc[r[n]].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            x = source[n[idx]].reshape(-1, 3)
            for target in [point, head]:
                y = np.repeat(target[idx], len(loc), axis=0)
                lines[idx] |= clear(scene, x, y).reshape(len(idx), -1)
            del mesh, scene, tri
        np.savez_compressed(path, n=n, pack=pack, point=point, head=head, lines=lines)

    def high(v):
        y = np.zeros(len(g))
        np.maximum.at(y, n, v)
        return y

    def total(v):
        return np.bincount(n, weights=v, minlength=len(g))

    point_vec = point - front[n]
    angle0 = angle(point_vec, gaze(now)[n])
    split = angle(point_vec, (t["aim"] - front)[n])
    prox = np.exp(-np.linalg.norm(point_vec, axis=1) / 900)
    away = angle0 >= 40
    multiple = split >= 40
    ego = vis[a[n], 2, i[n], slot[pack]]
    fresh = current[row[pack], slot[pack]]
    known = count[a]
    tnew = dict(
        contacts=known,
        extra_seen=total(ego),
        extra_clear=total(lines[:, 0]),
        extra_cross=total(lines[:, 0] & multiple),
        extra_forward=total(lines[:, 3]),
        extra_back=total(lines[:, 5]),
    )
    marg = np.c_[
        known,
        known > 0,
        total(fresh),
        total(ego),
        high(prox),
        high(multiple),
        high(prox * multiple),
        high(away),
        total(away),
    ]

    def expose(line):
        return np.c_[
            total(line),
            high(line),
            high(line * prox),
            high(line & multiple),
            high(line & away),
            high(line & fresh),
            high(line * prox * multiple),
            high(line * prox * away),
        ]

    blocks = dict(contacts=marg, clear=expose(lines[:, 0]), earlier=expose(lines[:, 1]))
    for key, start in (("risk", 2), ("reverse", 5), ("lag", 8), ("swapped", 11)):
        x1 = lines[:, start]
        x2 = lines[:, start + 1]
        x3 = lines[:, start + 2]
        blocks[key] = np.c_[
            expose(x2),
            total(x1),
            total(x3),
            high(x3 * prox),
            high(x2 & ~lines[:, 0]),
            high(x1 * prox),
            high(x3 * multiple),
        ]
    return blocks, tnew, front, now, peer


def design(d, t, a, z, x, forms):
    blocks, info, front, now, peer = contacts(d, z, t, a)
    g = np.arange(len(a))

    def pool(v):
        return grouped(a, v)[a]

    def highest(v):
        temp = np.zeros((len(a), 10))
        temp[g, t["i"]] = v
        start = np.searchsorted(a, a)
        base = np.maximum.reduceat(temp, np.unique(start), axis=0)[a]
        base[g, t["i"]] = 0
        return base.max(1)

    # Does a different helper have a current or projected line toward
    # the victim's last estimated contact, given their own readiness?
    score = np.exp(-t["error"] / 15)
    close = np.exp(-t["gap"] / 600)
    ready = t["ready"]
    relative = np.zeros((a[-1] + 1, 10, 3))
    relative[a, t["i"]] = front
    mask = np.zeros(relative.shape[:2], bool)
    mask[a, t["i"]] = True
    exists = mask[a]
    exists[g, t["i"]] = False
    gap = np.linalg.norm(relative[a] - front[:, None], axis=2)
    nearest = np.where(exists, gap, 1e6).min(1)
    info["peer_gap"] = nearest
    z0 = t["wall"] & t["ready"] & (t["error"] <= 15)
    near = t["gap"] < 500
    watch = (pool(z0) - z0) > 0
    info.update(stacked=watch, partner_near=nearest < 500, spare=pool(near) - near)
    margin = np.c_[
        np.exp(-nearest / 500),
        highest(t["active"]),
        highest(close),
        highest(ready),
        highest(score),
        highest(t["seen"]),
        pool(t["hp"]) / 100,
        pool(now[:, 7]) / 5000,
        pool(t["steps"]),
        pool(t["loud"]),
        pool(t["shared"]),
    ]

    def strength(line, aim, kit):
        return np.c_[
            highest(line * aim),
            highest(line * kit * close),
            highest(line * kit * aim),
            highest(line * t["active"]),
            highest(line * t["active"] * aim),
            highest(line * kit * aim * t["known"]),
            highest(line * kit * aim * t["shared"]),
        ]

    blocks["other"] = margin
    blocks["help"] = np.c_[strength(t["wall"], score, ready), strength(t["forward"], score, ready)]
    blocks["back_help"] = np.c_[strength(t["wall"], score, ready), strength(t["mirror"], score, ready)]
    blocks["wrong_help"] = np.c_[
        strength(t["wall"], score[peer], ready[peer]), strength(t["forward"], score[peer], ready[peer])
    ]
    blocks["solo"] = np.c_[
        t["foes"] == 1,
        t["allies"] == 1,
        t["foes"] - t["allies"],
        t["hp"] / 100,
        t["hp"] < 40,
        t["active"],
        t["quiet"],
        t["known"],
        t["seen"],
        t["same"],
        t["gap"] / 1000,
        now[:, 7] / 5000,
        now[:, 8].clip(0, 30) / 30,
        t["speed"] / 250,
        t["ready"],
        t["forward"],
        t["steps"],
        t["loud"],
        close,
        score,
    ]
    setup = {k: forms[k] for k in ("basic", "team", "forward", "full", "prior", "peer", "reverse", "lag")}
    mats = [x]

    def add(key, base, columns):
        start = sum(v.shape[1] for v in mats)
        setup[key] = np.r_[setup[base], start : start + columns.shape[1]]
        mats.append(columns)

    add("additional", "full", blocks["contacts"])
    add("line", "additional", blocks["clear"])
    add("exposure", "line", blocks["risk"])
    add("rewind", "line", blocks["reverse"])
    add("stale", "line", blocks["lag"])
    add("swap", "line", blocks["swapped"])
    add("formation", "full", margin)
    add("support", "formation", blocks["help"])
    add("wrong", "formation", blocks["wrong_help"])
    add("backwards", "formation", blocks["back_help"])
    add("joint", "support", np.c_[blocks["contacts"], blocks["clear"], blocks["risk"]])
    setup["mean"] = np.array([0])
    add("personal", "mean", blocks["solo"])
    add(
        "compact",
        "personal",
        np.c_[
            margin,
            watch,
            info["extra_forward"],
            info["extra_clear"],
            info["extra_seen"],
            info["extra_cross"],
            info["contacts"],
        ],
    )
    return np.column_stack(mats), setup, info


def conditional_state(t, a, x, forms, info):
    g = np.arange(len(a))
    peer = np.where(a == np.roll(a, -1), g + 1, np.searchsorted(a, a))
    # Public numbers and friendly HP plus resources. Avoid counting
    # repeated roles separately in team-level features.
    allies, foes = t["allies"], t["foes"]
    equipped = x[:, 10]
    hp = grouped(a, t["hp"] / 100)[a]
    strength = grouped(a, equipped)[a]
    size = np.c_[
        np.ones(len(a)),
        t["i"] < 5,
        allies,
        foes,
        allies - foes,
        allies == 1,
        foes == 1,
        (allies - foes) ** 2,
        hp,
        strength,
        t["known"],
        x[:, 5],
    ]
    health = np.c_[t["hp"] / 100, equipped, t["hp"] < 45, t["flash"], t["ready"], t["active"], t["quiet"]]
    move = np.c_[
        t["gap"] / 900,
        np.exp(-t["gap"] / 450),
        t["speed"] / 250,
        t["turn"] / 90,
        t["gain"] / 60,
        t["error"] / 90,
        t["wall"],
        t["seen"],
        t["shared"],
        t["prior"],
    ]
    gun = np.c_[t["steps"], t["loud"], t["shots"]]
    support = np.c_[info["partner_near"], info["spare"], info["stacked"], info["contacts"], info["extra_clear"]]

    def add(key, table):
        k0 = x.shape[1] + sum(f.shape[1] for f in matrices)
        matrices.append(table)
        forms[key] = np.arange(k0, k0 + table.shape[1])

    matrices = []
    add("roster", size)
    add("status", np.c_[size, health])
    add("posture", np.c_[size, health, move])
    add("sound", np.c_[size, health, move, gun])
    add("role", np.c_[size, health, move, gun, support, t["forward"], info["extra_forward"]])
    add("mirror", np.c_[size, health, move, gun, support, t["mirror"], info["extra_back"]])
    add(
        "alternate",
        np.c_[
            size, health[peer], move[peer], gun[peer], support[peer], t["forward"][peer], info["extra_forward"][peer]
        ],
    )
    return np.column_stack([x, *matrices]), forms


def conditional(d, t, a, x, forms, truth):
    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_inverse=True, return_index=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    eligible = t["trade"]
    # Fit among realized traders in training folds only. Predict for
    # every held candidate, regardless of future trade or survival.
    goal = np.column_stack(list(truth.values())).astype(float)
    pred = {key: np.zeros_like(goal) for key in forms}
    for train, test in splits:
        fit_rows = eligible & train[code]
        held = test[code]
        mat = x[fit_rows]
        g = mat.T @ mat
        rhs = mat.T @ goal[fit_rows]
        for key, c in forms.items():
            reg = np.eye(len(c)) * 30
            reg[0, 0] = 0
            beta = np.linalg.solve(g[np.ix_(c, c)] + reg, rhs[c])
            pred[key][held] = (x[np.ix_(held, c)] @ beta).clip(0, 1)
    return {k: dict(zip(truth, v.T, strict=True)) for k, v in pred.items()}


def pulses(d, t, a, z):
    # Rebuild the anonymous step masks across radii. Emitter identity
    # and source distance are used only to implement the proxy and for
    # retrospective audits, never passed to a role or win predictor.
    ev, fall, killer, gun = events(d, z)
    ev = ev[(ev[:, 5] == 3) & (ev[:, 2] >= 0)]
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    st, en = np.searchsorted(ev[:, 0], [r, r + 1])
    size = en - st
    b = np.repeat(np.arange(len(a)), size)
    x = ev[np.repeat(st - np.cumsum(size) + size, size) + np.arange(len(b))]
    age = t["clock"][b] - x[:, 1]
    active = (age >= 0) & (age < 24) & (x[:, 2] != i[b])
    b, source, age = b[active], x[active, 2], age[active]
    lag = t["age"][b] - age
    hi = z["off"].searchsorted(lag)
    lo = hi - 1
    assert np.all(z["off"][hi] <= t["age"][b])
    f = (lag - z["off"][lo]) / (z["off"][hi] - z["off"][lo])

    def point(w):
        old = z["x"][e[b], lo, w, :3]
        now = z["x"][e[b], hi, w, :3]
        return old * (1 - f[:, None]) + now * f[:, None]

    distance = np.linalg.norm(point(i[b]) - point(source), axis=1)
    friendly = i[b] // 5 == source // 5

    def mask(q):
        return np.bincount(b[q], minlength=len(a)) > 0

    pulse = {}
    for key, radius in [("close", 700), ("step", 1100), ("wide", 1500)]:
        keep = (age < 8) & (distance <= radius)
        pulse[key] = mask(keep) & ~mask(keep & friendly)
    np.testing.assert_array_equal(pulse["step"], t["steps"])
    with np.load(OUT / "cedarview-cues-local.npz") as q:
        np.testing.assert_array_equal(q["e"][a], e)
        messages = q["heard"][a, i, 0]
    np.testing.assert_array_equal(messages[:, 0], t["steps"])
    peer = np.where(np.roll(a, -1) == a, np.arange(len(a)) + 1, np.searchsorted(a, a))
    last = (age >= 8) & (age < 16) & (distance <= 700)
    pulse["close_prior"] = mask(last) & ~mask(last & friendly)
    pulse["close_peer"] = pulse["close"][peer]
    fresh = (age < 8) & (distance <= 1100)
    exact = mask(fresh & ~friendly)
    # Negative timing and actor controls, plus a team-pulse summary.
    pulse.update(
        prior=messages[:, 1], older=messages[:, 2], peer=t["steps"][peer], shared=grouped(a, t["steps"])[a] > 0
    )
    pulse["other"] = (grouped(a, t["steps"])[a] - t["steps"]) > 0
    # Retrospective source questions, not features.
    same = source == killer[r[b], j[b]]
    after = source == killer[r[b], i[b]]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    coverage = np.isin(demos[r], np.unique(demos[ev[:, 0]]))
    audit = dict(
        covered=coverage,
        opponent=exact,
        masked=exact & ~t["steps"],
        original=t["steps"] & mask(fresh & same),
        additional=t["steps"] & mask(fresh & ~same & ~friendly),
        later=t["steps"] & mask(fresh & after),
        later_close=pulse["close"] & mask(fresh & after & (distance <= 700)),
        fresh=t["steps"] & ~messages[:, 1:].any(1),
        alternative=peer != np.arange(len(a)),
    )
    return pulse, audit


def step_models(d, t, a, z, x, spec):
    pulse, audit = pulses(d, t, a, z)
    start = x.shape[1]
    fields = np.column_stack(list(pulse.values()))
    keys = {k: start + i for i, k in enumerate(pulse)}
    x = np.c_[x, fields]
    for k in keys:
        spec["cue_" + k] = np.r_[spec["posture"], keys[k]]
    base = np.r_[spec["posture"], keys["shared"]]
    spec["common"] = base
    for k in ("step", "prior", "older", "peer"):
        spec["plus_" + k] = np.r_[base, keys[k]]
    return x, spec, pulse, audit


def solve():
    d, index, t, x, forms, a, z, y, m = context()
    x, spec, info = design(d, t, a, z, x, forms)
    target = np.column_stack(list(y.values()))
    direct = {}
    keep = ("basic", "team", "forward", "full", "prior", "peer", "reverse", "lag", "support", "joint")
    for key, values in fit(d, t["r"], x, target, {k: spec[k] for k in keep}).items():
        direct[key] = {name: v / np.maximum(1, grouped(a, v)[a]) for name, v in zip(y, values.T, strict=True)}
    x, spec = conditional_state(t, a, x, spec, info)
    x, spec, pulse, audit = step_models(d, t, a, z, x, spec)
    q = conditional(d, t, a, x, spec, y)
    p = {key: {name: t["p_trade"] * v for name, v in cols.items()} for key, cols in q.items()}
    # Ensure logical nesting of display probabilities. Three classes:
    # lost before original deadline, lost after it, or remains alive.
    final = p["compact"].copy()
    final["durable"] = np.minimum(final["durable"], final["hold"])
    final["back"] = np.minimum(final["back"], t["p_trade"] - final["durable"])
    final["late_hold"] = np.minimum(final["late_hold"], final["hold"])
    final["early_hold"] = final["hold"] - final["late_hold"]
    final["late_durable"] = np.minimum.reduce([final["late_durable"], final["durable"], final["late_hold"]])
    final["early_back"] = np.minimum(final["early_back"], final["back"])
    final["clean"] = np.minimum(final["clean"], final["durable"])
    np.testing.assert_allclose(final["paid"] + final["hold"], t["p_trade"], atol=1.0e-7)
    p["display"] = final
    exports = dict(
        **t,
        **m,
        **info,
        **y,
        step_close=pulse["close"],
        step_prior=pulse["prior"],
        step_older=pulse["older"],
        step_peer=pulse["peer"],
        given_step_back=q["cue_step"]["back"],
        given_posture_back=q["posture"]["back"],
    )
    exports.update(
        given_close_back=q["cue_close"]["back"],
        given_close_prior_back=q["cue_close_prior"]["back"],
        given_close_peer_back=q["cue_close_peer"]["back"],
    )
    for group, table in (("p", final), ("direct", direct["full"]), ("given", q["compact"])):
        for key, val in table.items():
            exports[group + "_" + key] = val
    np.savez_compressed(OUT / "aspenview-write-local.npz", **exports)
    (OUT / "aspenview-write-local.npz").replace(OUT / "aspenview-local.npz")
    return d, t, a, y, m, info, direct, q, p, pulse, audit


def score(d, t, a, y, m, info, direct, q, p, rows):
    first_idx = np.searchsorted(a, np.arange(a.max() + 1))
    r = t["r"][first_idx]
    k = first(r, t["clock"][first_idx], t["p_win"][first_idx])
    for scope, ix in [("all", np.arange(len(r))), ("round", k)]:
        boot = bootstrap(d, r[ix])
        for name in ("hold", "paid", "durable", "back", "convert", "late_hold", "late_durable"):

            def loss(v, obs=y[name]):
                delta = v - obs
                return grouped(a, delta**2) + grouped(a, delta) ** 2

            def base(k, label=name):
                return direct[k][label]

            tests = [
                ("display", "direct", p["display"][name], base("full")),
                ("display", "frequency", p["display"][name], p["mean"][name]),
                ("display", "roster", p["display"][name], p["roster"][name]),
                ("role", "alternate", p["role"][name], p["alternate"][name]),
                ("role", "mirror", p["role"][name], p["mirror"][name]),
                ("display", "support", p["display"][name], p["support"][name]),
            ]
            if scope == "all":
                for model, ref in [
                    ("full", "basic"),
                    ("full", "team"),
                    ("full", "forward"),
                    ("full", "prior"),
                    ("full", "peer"),
                    ("full", "reverse"),
                    ("full", "lag"),
                    ("joint", "full"),
                ]:
                    tests.append((model, ref, base(model), base(ref)))
            for model, ref, left, right in tests:
                v1, v2 = loss(left)[ix], loss(right)[ix]
                rows.append(
                    dict(
                        test="joint",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=name,
                        n=len(ix),
                        rate=grouped(a, y[name])[ix].mean(),
                        a=v1.mean(),
                        b=v2.mean(),
                        **boot(v2 - v1),
                    )
                )
    for scope, mask in [
        ("conditional", t["trade"]),
        ("full_clock", t["trade"] & m["full_trade"]),
        ("multiple", t["trade"] & (t["foes"] >= 2) & (t["allies"] >= 2)),
        ("active", t["trade"] & (m["opponents_after"] > 0)),
    ]:
        g = np.flatnonzero(mask)
        boot = bootstrap(d, t["r"][g])
        for name in ("hold", "durable", "back", "convert", "clean"):
            comparisons = [("compact", "mean"), ("compact", "roster"), ("role", "alternate"), ("role", "status")]
            if scope == "conditional":
                comparisons.extend(
                    [
                        ("roster", "mean"),
                        ("status", "roster"),
                        ("posture", "status"),
                        ("sound", "posture"),
                        ("role", "mirror"),
                        ("role", "sound"),
                        ("joint", "role"),
                        ("line", "additional"),
                        ("exposure", "line"),
                        ("exposure", "rewind"),
                        ("exposure", "stale"),
                        ("exposure", "swap"),
                        ("support", "formation"),
                        ("support", "wrong"),
                        ("support", "backwards"),
                    ]
                )
            for model, ref in comparisons:
                v1 = (q[model][name][g] - y[name][g]) ** 2
                v2 = (q[ref][name][g] - y[name][g]) ** 2
                rows.append(
                    dict(
                        test="traders",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=name,
                        n=len(g),
                        rate=y[name][g].mean(),
                        a=v1.mean(),
                        b=v2.mean(),
                        **boot(v2 - v1),
                    )
                )


def aftermath(d, t, y, m, info, q, rows):
    trade = t["trade"]
    r = t["r"]
    u = np.flatnonzero(trade)
    first_trade = u[first(r[u], t["clock"][u], t["p_trade"][u])]
    once = np.zeros(len(r), bool)
    once[first_trade] = True
    # Retrospective strata are diagnostics only. Nobody selected here
    # influences which episode gets a prospective alert.
    for scope, mask in [
        ("all", trade),
        ("first", once),
        ("active", trade & (m["opponents_after"] > 0)),
        ("both", trade & (m["opponents_after"] > 0) & (m["friends_after"] > 1)),
        ("complete", m["full_trade"]),
        ("baseline", trade & (t["foes"] > 1) & (t["allies"] > 1)),
    ]:
        k = np.flatnonzero(mask)
        early = t["early"][k]
        est = contrast(d, r[k], early)
        for name, v in dict(
            hold=y["hold"],
            lost=y["paid"],
            durable=y["durable"],
            back=y["back"],
            back32=y["early_back"],
            hurt=m["after_hurt"] < 999,
            deal=m["after_deal"] < 999,
            won=t["win"],
            expected=q["compact"]["convert"],
        ).items():
            rows.append(dict(test="timing", scope=scope, model="early", ref="late", label=name, **est(v[k])))
        est = contrast(d, r[k], y["durable"][k])
        for name, v in dict(
            win=t["win"],
            forecast=t["p_win"],
            adjusted=t["win"] - q["compact"]["convert"],
            roster=t["win"] - q["roster"]["convert"],
        ).items():
            rows.append(dict(test="return", scope=scope, model="survive", ref="lost", label=name, **est(v[k])))
    for key, mask in [
        ("all", trade),
        ("early", t["early"]),
        ("late", t["late"]),
        ("early_active", t["early"] & (m["opponents_after"] > 0)),
        ("late_active", t["late"] & (m["opponents_after"] > 0)),
    ]:
        k = np.flatnonzero(mask)
        boot = bootstrap(d, r[k])
        for ticks in [16, 32, 64, 96, 128]:
            for name, v in dict(
                death=m["after"], hurt=m["after_hurt"], deal=m["after_deal"], shot=m["after_shot"]
            ).items():
                z = v[k] <= ticks
                rows.append(
                    dict(
                        test="after",
                        scope=key,
                        label=name,
                        ticks=ticks,
                        n=len(k),
                        a=z.sum(),
                        rate=z.mean(),
                        **boot(z.astype(float)),
                    )
                )
    for key, mask in dict(
        already_firing=t["active"],
        known=t["known"],
        shared=t["shared"],
        ready=t["ready"],
        turn=t["gain"] > 8,
        step=t["steps"],
        gun=t["loud"],
        more=info["contacts"] > 0,
        danger=info["extra_forward"] > 0,
        supported=info["stacked"],
        near=info["partner_near"],
        opening=t["forward"] & ~t["wall"],
    ).items():
        k = np.flatnonzero(trade & (t["foes"] >= 2))
        est = contrast(d, r[k], mask[k])
        for name, v in dict(
            back=y["back"],
            residual=y["back"] - q["roster"]["back"],
            win=t["win"],
            adjusted=t["win"] - q["roster"]["convert"],
        ).items():
            rows.append(dict(test="signals", scope=key, label=name, **est(v[k])))


def alerts(d, t, y, direct, p, rows):
    for name, cuts in dict(
        hold=(0.2, 0.35),
        durable=(0.2, 0.3, 0.4),
        back=(0.04, 0.08),
        convert=(0.15, 0.25),
        late_hold=(0.12, 0.2),
        late_durable=(0.12, 0.2),
    ).items():
        for key, table in [("display", p["display"]), ("direct", direct["full"]), ("frequency", p["mean"])]:
            estimate = table[name]
            for cut in cuts:
                k = np.flatnonzero(estimate >= cut)
                if not len(k):
                    continue
                k = k[first(t["r"][k], t["clock"][k], estimate[k])]
                if len(k) < 10:
                    continue
                boot = bootstrap(d, t["r"][k])
                truth = y[name][k]
                lag = t["wait"][k][truth]
                rate = truth.mean()
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        label=name,
                        model=key,
                        n=len(k),
                        a=truth.sum(),
                        b=estimate[k].mean(),
                        rate=rate,
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        no_trade=(~t["trade"][k]).sum(),
                        back=y["back"][k].sum(),
                        win=t["win"][k].mean(),
                        **boot(truth - estimate[k]),
                    )
                )


def step_audit(d, t, a, y, m, pulse, audit, q, p, rows):
    base = t["trade"] & (t["foes"] > 1)
    k = np.flatnonzero(base)
    for name, v in {**pulse, **audit}.items():
        est = contrast(d, t["r"][k], v[k])
        for label, obs in dict(back=y["back"], residual=y["back"] - q["posture"]["back"]).items():
            rows.append(dict(test="pulse", scope=name, label=label, **est(obs[k])))
    # Anticipatory comparisons for every helper as well as conditional
    # diagnostics restricted retrospectively to actual traders.
    fresh = t["steps"]
    for scope, mask in [
        ("all", base),
        ("eligible", t["foes"] > 1),
        ("silent", base & t["quiet"] & ~t["seen"]),
        ("full", base & m["full_trade"]),
        ("active", base & (m["opponents_after"] > 0)),
        ("early", base & t["early"]),
        ("late", base & t["late"]),
        ("covered", base & audit["covered"]),
        ("spare", base & audit["alternative"]),
        ("hidden", base & ~t["seen"]),
        ("near", base & (t["gap"] < 500)),
        ("first", base),
    ]:
        ix = np.flatnonzero(mask)
        if scope == "first":
            ix = ix[first(t["r"][ix], t["clock"][ix], t["p_trade"][ix])]
        estimate = contrast(d, t["r"][ix], fresh[ix])
        for label, v in dict(
            back=y["back"],
            quick=y["early_back"],
            taken=m["after_hurt"] < 999,
            win=t["win"],
            residual=y["back"] - q["posture"]["back"],
        ).items():
            if scope == "eligible" and label not in ("back", "win"):
                continue
            rows.append(dict(test="step", scope=scope, label=label, **estimate(v[ix])))
        if scope not in ("all", "eligible", "covered", "spare", "silent", "first"):
            continue
        source = p if scope == "eligible" else q
        boot = bootstrap(d, t["r"][ix])
        for model, ref in [
            ("cue_step", "posture"),
            ("cue_step", "cue_peer"),
            ("cue_step", "cue_prior"),
            ("cue_step", "cue_older"),
            ("cue_close", "posture"),
            ("cue_close", "cue_close_prior"),
            ("cue_close", "cue_close_peer"),
            ("plus_step", "common"),
            ("plus_step", "plus_peer"),
            ("plus_step", "plus_prior"),
        ]:
            v1 = (source[model]["back"][ix] - y["back"][ix]) ** 2
            v2 = (source[ref]["back"][ix] - y["back"][ix]) ** 2
            rows.append(
                dict(
                    test="step_brier",
                    scope=scope,
                    model=model,
                    ref=ref,
                    label="back",
                    n=len(ix),
                    a=v1.mean(),
                    b=v2.mean(),
                    **boot(v2 - v1),
                )
            )
    # Does a pulse before the trade help prospectively? Keep first
    # threshold per round independent of whether that person trades.
    for cut in (0.1, 0.2, 0.3):
        chosen = (t["p_trade"] >= cut) & (t["foes"] >= 2)
        ix = np.flatnonzero(chosen)
        ix = ix[first(t["r"][ix], t["clock"][ix], t["p_trade"][ix])]
        for code in ("step", "close", "prior", "peer"):
            est = contrast(d, t["r"][ix], pulse[code][ix])
            for name, v in dict(
                trade=t["trade"],
                back=y["back"],
                durable=y["durable"],
                win=t["win"],
                adjusted=y["back"] - p["posture"]["back"],
            ).items():
                rows.append(dict(test="step_first", scope=str(cut), model=code, label=name, **est(v[ix])))
    # Source substitution is retrospective only. Estimate whether the
    # same person who stepped landed the opposing return kill.
    for code in ("step", "close"):
        ix = np.flatnonzero(base & pulse[code])
        src = audit["later" if code == "step" else "later_close"]
        for key, j in [("pulse", ix), ("back", ix[y["back"][ix]])]:
            boot = bootstrap(d, t["r"][j])
            rows.append(
                dict(
                    test="source",
                    model=code,
                    scope=key,
                    label="same",
                    n=len(j),
                    a=src[j].sum(),
                    rate=src[j].mean(),
                    **boot(src[j].astype(float)),
                )
            )


def leverage(d, t, a, y, pulse, q, p, rows):
    from scipy.spatial import cKDTree

    # Death-specific controls at the original choice point. Compare
    # helpers near potentially different step sources within the same
    # public clock. Each death contributes equally.
    for name in ("step", "close"):
        v = pulse[name]
        active = t["foes"] > 1
        left = v & active
        right = ~v & active
        count_l = grouped(a, left)
        count_r = grouped(a, right)
        k = np.flatnonzero((count_l > 0) & (count_r > 0))
        r = t["r"][np.searchsorted(a, k)]
        boot = bootstrap(d, r)
        for label, val in dict(
            back=y["back"],
            residual=y["back"] - p["posture"]["back"],
            trade=t["trade"],
            durable=y["durable"],
            gap=t["gap"],
        ).items():
            a1 = grouped(a, val * left)[k] / count_l[k]
            a2 = grouped(a, val * right)[k] / count_r[k]
            rows.append(
                dict(test="discordant", scope=name, label=label, n=len(k), a=a1.mean(), b=a2.mean(), **boot(a1 - a2))
            )
        # Within realized trades, pair across rounds. No labels from
        # later returns or the ultimate round result used for pairing.
        selected = active & t["trade"]
        marks = pd.factorize(d["map"].to_numpy()[t["r"]])[0]
        controls = np.c_[
            marks * 10,
            (t["i"] < 5) * 10,
            t["allies"] / 2,
            t["foes"] / 2,
            t["hp"] / 80,
            t["gap"].clip(max=1400) / 750,
            t["speed"] / 220,
            t["seen"] * 0.7,
            t["active"] * 0.7,
            t["p_trade"] / 0.35,
            t["p_win"] / 0.35,
            t["known"] * 0.7,
            t["quiet"] * 0.5,
        ]
        yes = np.flatnonzero(selected & left)
        no = np.flatnonzero(selected & right)
        distance, candidate = cKDTree(controls[no]).query(controls[yes], k=8, distance_upper_bound=1.9)
        u, v = np.where(np.isfinite(distance))
        l, r = yes[u], no[candidate[u, v]]
        used = set()
        pair = []
        for j in np.argsort(distance[u, v], kind="stable"):
            if t["r"][l[j]] == t["r"][r[j]] or l[j] in used or r[j] in used:
                continue
            pair.append(j)
            used.update((l[j], r[j]))
        k = np.r_[l[pair], r[pair]]
        est = contrast(d, t["r"][k], pulse[name][k])
        for label, val in dict(
            back=y["back"], pred=q["posture"]["back"], residual=y["back"] - q["posture"]["back"], win=t["win"]
        ).items():
            rows.append(dict(test="matched", scope=name, label=label, **est(val[k])))
        # Series and map omission ranges with the original fits fixed.
        for category in ("map", "series"):
            k = np.flatnonzero(selected)
            span = d[category].to_numpy()[t["r"][k]]
            for label, val in dict(back=y["back"], residual=y["back"] - q["posture"]["back"]).items():
                values = []
                for omit in np.unique(span):
                    ix = k[span != omit]
                    high = pulse[name][ix]
                    values.append(val[ix][high].mean() - val[ix][~high].mean())
                rows.append(
                    dict(
                        test="omit",
                        scope=name,
                        model=category,
                        label=label,
                        n=len(values),
                        a=np.min(values),
                        b=np.max(values),
                    )
                )


def main():
    d, t, a, y, m, info, direct, q, p, pulse, audit = solve()
    rows = []
    score(d, t, a, y, m, info, direct, q, p, rows)
    aftermath(d, t, y, m, info, q, rows)
    alerts(d, t, y, direct, p, rows)
    step_audit(d, t, a, y, m, pulse, audit, q, p, rows)
    leverage(d, t, a, y, pulse, q, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "aspenview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()

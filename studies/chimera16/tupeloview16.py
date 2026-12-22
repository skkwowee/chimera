"""Tupelo. Helper anticipation of a teammate's reported contact, development only.

Primary fixed before scoring. After a nonlethal gun injury at tick 0,
among silent helpers at +16 who have no sampled sight of the victim's
closest-to-gaze contact from impact through +16, test whether Turn
improves on Sound for Acquire. Acquire requires estimated sight of the
same opponent at any 8-tick sample +24..64. This is a replay measure
of potential contact. Hearing, intent and communication are unknown.

Yarn risk set at +16. Helpers alive, no own gun discharge at -31..16,
no opposing gun HP exchanged in +1..16. The victim need not still be
alive. Their impact report is frozen, assuming immediate communication.
Inputs contain no hidden enemy locations or attacker attribution.
Use shared friendly state, public live counts and estimated visual
reports with terrain, field of view, scope, smoke and flash filters.
Visibility history uses -16, -8, 0, 8 and 16 tick samples. Opponent
identities only match visible contacts and retrospective targets.

Outcomes after the forecast through injury +192 or earlier round end.
Harm means incoming gun HP or death. Open is first gunshot before harm.
Clean requires no gunfire, gun HP exchange or death for this helper
in the first 63 ticks. Late requires Clean and Open. Deal means giving
gun HP before harm. Named restricts Deal to the reported opponent,
Again adds Acquire no later than Named, Protect adds victim survival
through Named instead. Counter uses the true initial attacker as label.
Link is gun HP in either direction with the reported rival. Late_link
and Late_deal require Clean. Lost is helper death. Won is round victory.

Base includes friendly state, firing and sight. Motion adds current gap,
aim to report, recent motion and static eye and torso access. Context
adds ally step and gun counts, personal pulse flags in ticks -15..0.
Sound adds personal pulses in ticks 1..16. Prior uses -31..-16 and
Peer rotates to another living helper with self fallback. Wakeview
uses step and discharge messages within 1100 and 2000 units, excluding
125ms bins with in-range allied emissions. Missing means no pulse.
Turn tests alignment gain with receiver location fixed at forecast
versus Lag using -16..0 and Other substituting a living peer. Coupled
adds interactions with impact pulses. Swapped substitutes peer pulses
and Earlier uses older turns. Facing adds starting aim to Sound and
Start adds turn to Facing. Forward extends horizontal movement of the
last eight ticks out by 16 and 32 ticks with static map rays. Backward
reverses this and Old uses preceding movement. Fixed omits turn and
Weighted adds coupled interactions. None model collisions or penetration.
Anchor uses projected access, turn, ally pulses and impact gun cues.
Impact_step adds concurrent step estimates, with controls from a peer,
from -31..-16 and from 1..16.

Fits exclude test teams, tournament and map. Positive gains in Fit,
Gate and Tree favor the named Brier score over reference. Safe predicts
Clean times Open conditional on Clean. Gate uses Open times Late given
Open. Branches fit training data only, no future selection at scoring.
Tree uses boosted trees on Forward features. Pick selects one helper
per injury, Many requires at least two, near minimizes distance to the
injured player at impact and point minimizes range to the report.
Gain is pick hit rate difference. Possible counts injuries with a hit.

Call uses first threshold per round, then highest score. Early counts
failure of Clean. Linked and paid count Link and Deal among all calls.
Possible counts rounds with a hit. Lag is median seconds on hits. Second
counts hits at least one second ahead. Budget thresholds set from held
scores only to compare equal first-alert volumes retrospectively. Rate
minus forecast is the calibration gap. Drill requires no sampled sight
of any enemy at 0..16 and both rays to the report blocked. Opening means
a projected ray clears. First picks one earliest such case within each
category and round, maximizing prospective Acquire on ties. Gain there
is observed rate minus Turn prediction.

Pair compares one helper with and one without a given pulse in the same
injury, minimizing differences in impact aim /50, range /500 and prior
travel /45. Matched limits sum to 2.25 and Tight directly limits the
three differences to 45 degrees, 100 and 35 units. Fresh excludes older
pulses and delayed excludes impact pulses. Post and pre measure rotation
toward the report with location fixed at impact. Adj subtracts Anchor.
All behavior probes condition on continued eligibility through +16.
Series intervals are pointwise on fixed forecasts and matches. Multiple
comparisons, overlapping windows and confounding preclude causal claims.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from cedarview16 import closest
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def first(bits):
    return np.where(bits.any(1), bits.argmax(1) + 1, 999)


def select(d, z):
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ep, vis = f["ep"], f["visible"]
    j = z["j"][ep]
    contact, marked, summary = closest(z["x"][ep, 5], vis[2, np.arange(len(ep)), j], j)
    with np.load(OUT / "yarnview-local.npz") as f:
        a = np.flatnonzero(f["age"] == 16)
        e = f["e"][a]
        b = np.searchsorted(ep, e)
        np.testing.assert_array_equal(ep[b], e)
        i = f["i"][a]
        before = vis[2:5, b, i, contact[b]].any(0)
        keep = (contact[b] >= 0) & ~before
        which = a[keep]
        idx = b[keep]
        t = {
            k: f[k][which]
            for k in ("r", "e", "j", "i", "clock", "tick", "fire", "lag", "death", "outgoing", "answer", "ally_dead")
        }
    r, e, i, j = [t[k] for k in ("r", "e", "i", "j")]
    assert (z["tick"][e] + 16 == t["clock"]).all()
    assert (np.minimum.reduce([t[k] for k in ("fire", "death", "lag", "outgoing")]) > 16).all()
    n = len(e)
    target = contact[idx]
    assert (z["j"][e] == j).all()
    assert (target // 5 != i // 5).all()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(ep, f["ep"])
        sound = f["sound"][idx, :, :, :6]
        shots = f["shots"][idx, :, :6]
    assert not shots[np.arange(n), i].any()
    pose = z["x"][e[:, None], z["off"].searchsorted([-16, -8, 0, 8, 16])]
    assert (pose[np.arange(n), :, i, 5] > 0).all()
    screen = vis[:5, idx]
    personal = screen[:, np.arange(n), i]
    target_seen = screen[:, np.arange(n), :, target].transpose(0, 2, 1)
    assert not target_seen[np.arange(n), i, 2:].any()
    np.testing.assert_array_equal(target_seen[np.arange(n), j, 2], np.ones(n, bool))
    t.update(
        seconds=(t["clock"] - z["start"][e]) / 64,
        report=marked[idx],
        summary=summary[idx],
        seen=personal.any(2).T,
        shared=target_seen,
        screens=screen.any(-1).transpose(1, 2, 0),
        pose=pose,
        sound=sound,
        shots=shots,
    )
    # Future outcomes are separate from state.
    view = vis[5:, idx, i, target].T
    t["viewtime"] = np.where(view.any(1), first(view) * 8, 999)
    for key in ("fire", "lag", "death", "outgoing", "answer", "ally_dead"):
        t[key] = np.where(t[key] <= 192, t[key] - 16, 999)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    a, b = np.searchsorted(ev[:, 0], [r, r + 1])
    named = np.full((n, 2), 999)
    for q in range(n):
        _, when, who, victim, gun, kind, value = ev[a[q] : b[q]].T
        dt = when - t["clock"][q]
        hit = (dt > 0) & (dt <= 176) & (kind == 0) & (gun == 1) & (value > 0)
        for k, m in enumerate([(who == i[q]) & (victim == target[q]), (who == target[q]) & (victim == i[q])]):
            named[q, k] = dt[hit & m].min(initial=999)
    given, taken = named.T
    assert (given >= t["outgoing"]).all() and (taken >= t["lag"]).all()
    harm = np.minimum(t["lag"], t["death"])
    t["linked"] = np.minimum(given, taken)
    t["named"] = given
    clean = np.minimum.reduce([t["fire"], t["outgoing"], harm]) >= 64
    fire = t["fire"] < harm
    acquired = t["viewtime"] < 999
    labels = dict(
        acquire=acquired,
        open=fire,
        late=clean & fire,
        deal=t["outgoing"] < harm,
        named=given < harm,
        again=acquired & (given < harm) & (given >= t["viewtime"]),
        link=t["linked"] < 999,
        late_link=clean & (t["linked"] < 999),
        late_deal=clean & (t["outgoing"] < harm),
        protect=(given < harm) & (given < t["ally_dead"]),
        counter=t["answer"] < harm,
        lost=t["death"] < 999,
        clean=clean,
        won=d.win.to_numpy(int)[r] == (i < 5),
    )
    return t, labels


def rays(d, t):
    n = len(t["r"])
    row = np.arange(n)
    i = t["i"]
    pose = t["pose"][row, :, i]
    here = eye(pose[:, -1])
    move = here - eye(pose[:, -2])
    move[:, 2] = 0
    old = eye(pose[:, -2]) - eye(pose[:, -3])
    old[:, 2] = 0
    start = np.stack(
        [here, here + move * 2, here + move * 4, here - move * 2, here - move * 4, here + old * 2, here + old * 4], 1
    )
    goal = np.stack([eye(t["report"]), torso(t["report"])], 1)
    out = np.zeros((n, 7, 2), bool)
    for name, ids in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = np.repeat(start[ids], 2, axis=1)
        b = np.tile(goal[ids], (1, 7, 1))
        out[ids] = clear(scene, a.reshape(-1, 3), b.reshape(-1, 3)).reshape(-1, 7, 2)
        del mesh, scene, tri
    return out


def inputs(d, t):
    i, j, r = t["i"], t["j"], t["r"]
    n = len(r)
    row = np.arange(n)
    poses = t["pose"]
    prior, hit, now = (poses[:, k] for k in (0, 2, 4))
    u = now[row, i]
    f = hit[row, j]
    c = now[row, j]
    friend = eye(f)
    marker = torso(t["report"])
    offset = marker - eye(u)
    gap = norm(offset)
    spacing = norm(eye(u) - friend)
    direction = unit(offset)
    dist = np.exp(-gap / 600)
    role = np.arange(10)
    live = now[:, :, 5] > 0
    ally = (role // 5 == j[:, None] // 5) & live
    helpers = ally & (role != i[:, None]) & (role != j[:, None])
    order = (i[:, None] + np.arange(1, 6)) % 5 + (i // 5)[:, None] * 5
    peer = np.where(helpers.any(1), order[row, helpers[row[:, None], order].argmax(1)], i)
    shots = t["shots"]
    sound = t["sound"]
    known = t["shared"]
    static = rays(d, t)
    ready = (u[:, 8] > 0) & (u[:, 9] == 0) & (u[:, 14] <= 0)
    aim = angle(gaze(u), offset)
    ally_angle = angle(gaze(u), friend - eye(u))
    change = u[:, :3] - hit[row, i, :3]
    velocity = u[:, :3] - poses[row, 3, i, :3]
    lateral = unit(np.c_[direction[:, 1], -direction[:, 0], np.zeros(n)])

    def dot(a, b):
        return (a * b).sum(1)

    scope = t["seen"]
    t.update(
        gap=gap,
        spacing=spacing,
        aim=aim,
        ready=ready,
        blind=~scope[:, 2:].any(1),
        wall=~static[:, 0].any(1),
        live=c[:, 5] > 0,
        multiple=helpers.any(1),
    )
    base = np.c_[
        np.ones(n) * 4,
        i < 5,
        t["seconds"] / 100,
        ally.sum(1),
        live.sum(1),
        ready,
        u[:, 5:8] / [100, 100, 5000],
        u[:, 8].clip(0, 30) / 30,
        u[:, 9:12],
        u[:, 14] > 0,
        c[:, 5] / 100,
        c[:, 5] > 0,
        f[:, 5] / 100,
        c[:, 5] < f[:, 5],
        f[:, 7] / 5000,
        spacing / 1000,
        np.exp(-spacing / 600),
        ally_angle / 90,
        scope,
        known[row, i, :2],
        shots[row, j, :4].sum(1) / 3,
        shots[row, j, 4:].sum(1),
        (shots[:, :, 4:].sum(-1) * helpers).sum(1) / 5,
        (known[:, :, 4] * helpers).sum(1),
        known[row, j, 4],
        known[row, j, 3],
        (t["screens"][:, :, 4] * helpers).sum(1),
        t["summary"],
    ]
    motion = np.c_[
        gap / 1000,
        dist,
        aim / 90,
        np.exp(-aim / 20),
        aim < 15,
        aim < 40,
        norm(change) / 64,
        norm(velocity) / 32,
        dot(change, direction) / 64,
        dot(velocity, direction) / 32,
        dot(change, lateral) / 64,
        abs(dot(change, lateral)) / 64,
        abs(wrap(u[:, 3] - hit[row, i, 3])) / 90,
        abs(wrap(u[:, 3] - poses[row, 3, i, 3])) / 90,
        static[:, 0],
        static[:, 0].any(1) * np.exp(-aim / 20),
    ]

    def pulse(a):
        active = a.any(2)
        return np.c_[active, a.sum(2), active * dist[:, None], active * static[:, 0].any(1)[:, None]]

    def response(k, a, b):
        # Hold receiver and marker fixed to isolate actual aim rotation.
        point = marker - eye(now[row, k])
        old = angle(gaze(poses[row, a, k]), point)
        last = angle(gaze(poses[row, b, k]), point)
        v = old - last
        return np.c_[
            v / 60,
            v > 10,
            v > 25,
            v < -10,
            np.exp(-last / 15) - np.exp(-old / 15),
            (v > 10) * dist,
            (v > 10) * static[:, 0].any(1),
        ]

    initial = angle(gaze(hit[row, i]), offset)
    turn = response(i, 2, 4)
    lag = response(i, 0, 2)
    recent = sound[row, i, :, 4:6]
    before = sound[row, i, :, 2:4]
    t.update(
        turn=turn[:, 0] * 60,
        lagturn=lag[:, 0] * 60,
        step=recent[:, 0].any(1),
        gun=recent[:, 1].any(1),
        old_step=before[:, 0].any(1),
        old_gun=before[:, 1].any(1),
    )

    def react(v, a):
        return (v[:, :4, None] * a.any(2)[:, None]).reshape(n, -1)

    t.update(projected=static[:, 1:3].any((1, 2)), reverse=static[:, 3:5].any((1, 2)), old=static[:, 5:7].any((1, 2)))

    def path(a):
        return np.c_[a.reshape(n, -1), a.any(2), a.any((1, 2)) & t["wall"]]

    def isolated(a):
        return np.c_[a, a.any(1), a.sum(1), a.any(1) * dist, a.any(1) * static[:, 0].any(1)]

    blocks = dict(
        impact_step=isolated(before[:, 0]),
        impact_gun=isolated(before[:, 1]),
        old_step=isolated(sound[row, i, 0, :2]),
        later_step=isolated(recent[:, 0]),
        fake_step=isolated(sound[row, peer, 0, 2:4]),
        initial=np.c_[initial / 90, np.exp(-initial / 20), initial < 15, initial < 40],
        base=base,
        motion=motion,
        early=pulse(before),
        new=pulse(recent),
        peer=pulse(sound[row, peer, :, 4:6]),
        prior=pulse(sound[row, i, :, :2]),
        turn=turn,
        lag=lag,
        other=response(peer, 2, 4),
        coupled=react(turn, before),
        swapped=react(turn, sound[row, peer, :, 2:4]),
        earlier=react(lag, before),
        forward=path(static[:, 1:3].reshape(n, 2, 2)),
        backward=path(static[:, 3:5]),
        old=path(static[:, 5:7]),
    )
    blocks.update(
        squad=np.c_[(sound[:, :, 0, 4:].any(2) & helpers).sum(1), (sound[:, :, 1, 4:].any(2) & helpers).sum(1)]
    )
    widths = {}
    b = 0
    for key, v in blocks.items():
        widths[key] = np.arange(b, b + v.shape[1])
        b += v.shape[1]
    specs = {"base": widths["base"]}

    def add(name, parent, *parts):
        specs[name] = np.concatenate([specs[parent]] + [widths[k] for k in parts])

    add("motion", "base", "motion")
    add("context", "motion", "squad", "early")
    for key, name in [("new", "sound"), ("prior", "prior"), ("peer", "peer")]:
        add(name, "context", key)
    for key in ["turn", "lag", "other"]:
        add(key, "sound", key)
    for key in ["coupled", "swapped", "earlier", "forward", "backward", "old"]:
        add(key, "turn", key)
    add("facing", "sound", "initial")
    add("start", "facing", "turn")
    add("fixed", "sound", "forward")
    add("weighted", "forward", "coupled")
    add("anchor", "motion", "turn", "forward", "squad", "impact_gun")
    for name in ["impact_step", "old_step", "later_step", "fake_step"]:
        add(name, "anchor", name)
    x = np.column_stack(list(blocks.values())).astype(float) / 2
    return x, specs


def evaluate(d, t, y, p, out):
    r = t["r"]
    for scope, mask in dict(
        all=r >= 0, blind=t["blind"], wall=t["wall"], step=t["step"], gun=t["gun"], live=t["live"]
    ).items():
        ci = bootstrap(d, r[mask])
        for label, v in y.items():
            err = {k: (a[label][mask] - v[mask]) ** 2 for k, a in p.items()}
            for name, ref in [
                ("turn", "sound"),
                ("turn", "lag"),
                ("turn", "other"),
                ("sound", "context"),
                ("sound", "peer"),
                ("sound", "prior"),
                ("coupled", "turn"),
                ("coupled", "swapped"),
                ("coupled", "earlier"),
                ("impact_step", "anchor"),
                ("impact_step", "fake_step"),
                ("impact_step", "later_step"),
                ("impact_step", "old_step"),
                ("start", "facing"),
                ("forward", "fixed"),
                ("weighted", "forward"),
                ("motion", "base"),
                ("forward", "turn"),
                ("forward", "old"),
                ("forward", "backward"),
            ]:
                if scope != "all" and (
                    label not in ["acquire", "late", "named"] or ref not in ["sound", "context", "turn"]
                ):
                    continue
                out.append(
                    dict(
                        test="fit",
                        scope=scope,
                        task=label,
                        name=name,
                        ref=ref,
                        n=mask.sum(),
                        events=v[mask].sum(),
                        brier=err[name].mean(),
                        base=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )


def rank_and_calls(d, t, y, p, out):
    from cedarviewlink16 import conditional

    r = t["r"]
    clean = np.minimum.reduce([t[k] for k in ("fire", "lag", "death", "outgoing")]) >= 64
    x = t["features"]
    forms = t["models"]
    aid = conditional(d, r, x, forms, y["open"][:, None], clean, ["forward"])["forward"][:, 0]
    late = conditional(d, r, x, forms, y["late"][:, None], y["open"], ["forward"])["forward"][:, 0]
    p["safe"] = {"late": p["forward"]["clean"] * aid}
    p["gate"] = {"late": p["forward"]["open"] * late}
    ci = bootstrap(d, r)
    for name in ["safe", "gate"]:
        err = (p[name]["late"] - y["late"]) ** 2
        base = (p["forward"]["late"] - y["late"]) ** 2
        out.append(
            dict(
                test="gate",
                task="late",
                name=name,
                ref="forward",
                n=len(r),
                events=y["late"].sum(),
                brier=err.mean(),
                base=base.mean(),
                **ci(base - err),
            )
        )
    nonlinear(d, t, y, p, out)
    seq = t["e"]
    _, g = np.unique(seq, return_inverse=True)
    eligible = np.bincount(g) >= 2
    for task in ["acquire", "link", "named", "late", "open", "deal", "late_link"]:
        possible = np.bincount(g, y[task]) > 0
        for case in ["all", "many"]:
            ok = eligible if case == "many" else eligible | ~eligible
            k = np.flatnonzero(ok)
            firsts = np.array([], dtype=int)
            for key in ["forward", "turn", "sound", "context", "old", "backward", "peer", "other", "near", "point"]:
                if key in p:
                    v = p[key][task]
                elif key == "near":
                    v = -t["spacing"]
                else:
                    v = -t["gap"]
                order = np.lexsort((t["i"], -v, g))
                sel = order[np.unique(g[order], return_index=True)[1]][k]
                assert (g[sel] == k).all()
                if key == "forward":
                    firsts = sel
                else:
                    if case == "all" and key != "turn":
                        continue
                    value = y[task][firsts].astype(float)
                    ref = y[task][sel].astype(float)
                    out.append(
                        dict(
                            test="pick",
                            scope=case,
                            task=task,
                            name="forward",
                            ref=key,
                            n=len(k),
                            possible=possible[k].sum(),
                            events=value.sum(),
                            reference=ref.sum(),
                            **bootstrap(d, r[sel])(value - ref),
                        )
                    )
    for task, levels, keys, lag in [
        ("acquire", [0.2, 0.35], ["forward", "turn"], "viewtime"),
        ("named", [0.15, 0.25], ["forward", "turn"], "named"),
        ("open", [0.4, 0.6], ["forward", "turn"], "fire"),
        ("late", [0.15, 0.20, 0.25, 0.30], ["turn", "forward", "safe", "gate", "tree"], "fire"),
        ("late_link", [0.1, 0.15], ["forward"], "linked"),
        ("link", [0.3, 0.4], ["forward", "turn"], "linked"),
    ]:
        for model in keys:
            score = p[model][task]
            for level in levels:
                eligible = np.flatnonzero(score >= level)
                order = eligible[np.lexsort((t["i"][eligible], -score[eligible], t["clock"][eligible]))]
                sel = order[np.unique(r[order], return_index=True)[1]]
                if len(sel) < 20:
                    continue
                a = sel[y[task][sel]]
                dt = t[lag][a]
                out.append(
                    dict(
                        test="call",
                        task=task,
                        name=model,
                        cut=level,
                        n=len(sel),
                        events=len(a),
                        reference=score[sel].mean(),
                        rate=len(a) / len(sel),
                        false=len(sel) - len(a),
                        rounds=np.unique(r).size,
                        possible=np.unique(r[y[task]]).size,
                        lag=np.median(dt) / 64 if len(a) else np.nan,
                        second=(dt >= 64).sum(),
                        early=(~clean[sel]).sum(),
                        won=y["won"][sel].mean(),
                        linked=y["link"][sel].sum(),
                        paid=y["deal"][sel].sum(),
                        **bootstrap(d, r[sel])(y[task][sel] - score[sel]),
                    )
                )
                if model == "forward" and task == "late" and level == 0.20:
                    for keep in [y[task] & y["link"], ~y[task] & clean]:
                        v = sel[keep[sel]]
                        if len(v):
                            b = v[np.argmax(score[v])]
                            print(
                                "late case",
                                r[b],
                                t["e"][b],
                                t["clock"][b],
                                t["i"][b],
                                t["j"][b],
                                score[b],
                                t["fire"][b],
                                t["linked"][b],
                                t["turn"][b],
                                y["won"][b],
                            )


def matched(d, t, y, out, p):
    # Within-injury acoustic contrast. Matching uses the marker and
    # own pose frozen at impact. Comparing turns does not identify intent.
    row = np.arange(len(t["r"]))
    eye0 = eye(t["pose"][row, 2, t["i"]])
    point = torso(t["report"]) - eye0
    dist = norm(point)
    pose = t["pose"][row, :, t["i"]]
    error = np.stack([angle(gaze(pose[:, k]), point) for k in range(5)], 1)
    pre = error[:, 0] - error[:, 2]
    post = error[:, 2] - error[:, 4]
    velocity = pose[:, 2, :3] - pose[:, 0, :3]
    step = norm(velocity)
    sound = t["sound"][row, t["i"]]
    e = t["e"]
    table = np.full((e.max() + 1, 10), -1)
    table[e, t["i"]] = row
    for channel, label in [(0, "step"), (1, "gun")]:
        old = sound[:, channel, :2].any(1)
        middle = sound[:, channel, 2:4].any(1)
        last = sound[:, channel, 4:].any(1)
        for mode, yes, no in [
            ("impact", middle, ~middle),
            ("fresh", middle & ~old, ~middle & ~old),
            ("delayed", last & ~middle, ~last & ~middle),
            ("old", old, ~old),
        ]:
            a, b = np.where(yes[:, None] & no[table[e]] & (table[e] >= 0))
            b = table[e[a], b]
            cost = abs(error[a, 2] - error[b, 2]) / 50 + abs(dist[a] - dist[b]) / 500 + abs(step[a] - step[b]) / 45
            order = np.argsort(cost, kind="stable")
            use = order[np.unique(e[a[order]], return_index=True)[1]]
            tight = (
                (abs(dist[a] - dist[b]) <= 100)
                & (abs(step[a] - step[b]) <= 35)
                & (abs(error[a, 2] - error[b, 2]) <= 45)
            )
            ok = order[tight[order]]
            hard = ok[np.unique(e[a[ok]], return_index=True)[1]]
            for tag, keep in [("all", use), ("matched", use[cost[use] < 2.25]), ("tight", hard)]:
                if len(keep) < 25:
                    continue
                u, v = a[keep], b[keep]
                assert np.all(e[u] == e[v])
                ci = bootstrap(d, t["r"][u])
                metrics = dict(
                    pre=pre,
                    post=post,
                    diff=post - pre,
                    turn=post > 10,
                    acquire=y["acquire"],
                    open=y["open"],
                    named=y["named"],
                    late=y["late"],
                    link=y["link"],
                    gap=dist,
                    aim=error[:, 2],
                    adj_open=y["open"] - p["anchor"]["open"],
                    adj_late=y["late"] - p["anchor"]["late"],
                )
                for key, data in metrics.items():
                    if key.startswith("adj") and label != "step":
                        continue
                    if (mode != "impact" or tag == "all") and key not in ["post", "diff", "acquire", "open", "link"]:
                        continue
                    left = data[u].astype(float)
                    right = data[v].astype(float)
                    out.append(
                        dict(
                            test="pair",
                            scope=mode,
                            task=key,
                            name=label,
                            ref=tag,
                            n=len(u),
                            rate=left.mean(),
                            reference=right.mean(),
                            **ci(left - right),
                        )
                    )


def nonlinear(d, t, y, p, out):
    from exactbridge16 import partners
    from sklearn.ensemble import HistGradientBoostingClassifier

    r = t["r"]
    x = t["features"][:, t["models"]["forward"]]
    task = "late"
    score = np.zeros(len(r))
    for tr, te in partners(d, r, 0, "both", True):
        tree = HistGradientBoostingClassifier(
            max_iter=45,
            max_leaf_nodes=8,
            min_samples_leaf=55,
            l2_regularization=8,
            learning_rate=0.09,
            max_bins=32,
            early_stopping=False,
            random_state=16,
        )
        tree.fit(x[tr], y[task][tr])
        score[te] = tree.predict_proba(x[te])[:, 1]
    p["tree"] = {task: score}
    for ref in ["forward", "safe"]:
        err = (score - y[task]) ** 2
        baseline = (p[ref][task] - y[task]) ** 2
        out.append(
            dict(
                test="tree",
                task=task,
                name="tree",
                ref=ref,
                n=len(r),
                events=y[task].sum(),
                brier=err.mean(),
                base=baseline.mean(),
                **bootstrap(d, r)(baseline - err),
            )
        )
    # Conservative comparison at common first-alert budgets. Thresholds
    # selected retrospectively from held scores, never outcomes.
    for budget in [150, 400, 700]:
        for model in ["forward", "safe", "tree"]:
            v = p[model][task]
            seq = np.lexsort((-v, r))
            peak = v[seq[np.unique(r[seq], return_index=True)[1]]]
            cut = np.sort(peak)[-budget]
            a = np.flatnonzero(v >= cut)
            k = a[np.lexsort((t["i"][a], -v[a], t["clock"][a]))]
            pick = k[np.unique(r[k], return_index=True)[1]]
            good = pick[y[task][pick]]
            dt = t["fire"][good]
            out.append(
                dict(
                    test="budget",
                    task=task,
                    name=model,
                    n=len(pick),
                    events=len(good),
                    cut=cut,
                    rate=len(good) / len(pick),
                    reference=v[pick].mean(),
                    false=len(pick) - len(good),
                    early=(~y["clean"][pick]).sum(),
                    lag=np.median(dt) / 64,
                    linked=y["link"][pick].sum(),
                    paid=y["deal"][pick].sum(),
                    won=y["won"][pick].mean(),
                    **bootstrap(d, r[pick])(y[task][pick] - v[pick]),
                )
            )


def passage(d, t, y, p, out):
    base = t["blind"] & t["wall"]
    approach = t["projected"]
    scopes = dict(
        opening=base & approach,
        remain=base & ~approach,
        forward_only=base & approach & ~t["reverse"],
        backward_only=base & ~approach & t["reverse"],
        latest=base & approach & ~t["old"],
        stale=base & ~approach & t["old"],
        alive=base & approach & t["live"],
        dead=base & approach & ~t["live"],
    )
    r = t["r"]
    for name, mask in scopes.items():
        ids = np.flatnonzero(mask)
        if len(ids) < 20:
            continue
        order = ids[np.lexsort((t["i"][ids], -p["forward"]["acquire"][ids], t["clock"][ids]))]
        firsts = order[np.unique(r[order], return_index=True)[1]]
        for tag, k in [("drill", ids), ("first", firsts)]:
            if len(k) < 15:
                continue
            ci = bootstrap(d, r[k])
            for key in ["acquire", "open", "named", "link", "late", "lost", "won"]:
                hit = y[key][k]
                baseline = p["turn"][key][k]
                v = p["forward"][key][k]
                out.append(
                    dict(
                        test=tag,
                        scope=name,
                        task=key,
                        name="forward",
                        ref="turn",
                        n=len(k),
                        events=hit.sum(),
                        reference=baseline.mean(),
                        rate=hit.mean(),
                        estimate=v.mean(),
                        **ci(hit - baseline),
                    )
                )


def run():
    d = development()[0]
    z = read()
    t, y = select(d, z)
    x, specs = inputs(d, t)
    output = fit(d, t["r"], x, np.column_stack(list(y.values())), specs)
    p = {k: {label: a[:, i] for i, label in enumerate(y)} for k, a in output.items()}
    out = []
    t.update(features=x, models=specs)
    evaluate(d, t, y, p, out)
    matched(d, t, y, out, p)
    passage(d, t, y, p, out)
    rank_and_calls(d, t, y, p, out)
    pd.DataFrame(out).to_csv(OUT / "tupeloview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

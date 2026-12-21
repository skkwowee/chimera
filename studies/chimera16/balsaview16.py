"""Friendly access after an injury in 5v5. Development only.

Primary fixed before inspection: held Brier gain for Counter of projected
helper-to-ally-sector access over identical current access with full
motion and cues. At +16 ticks from a fresh gun injury, all ten alive and
preplant. Helper has no own shot from -31 through +16, no opposing gun
HP received in +1..16 and no estimated rival sight at 0,8,16. Verify
no opposing gun HP dealt during this interval. Counter is helper gun HP
to the initial attacker before any gun HP taken or death during +1..128
from this pause. Series intervals hold development predictions fixed.

Positions are shared friendly telemetry. Assume the injured player j can
report the last estimated visible contact among samples 0,8,16, using
nearest crosshair angle. Otherwise use a 600-unit probe down j's current
gaze. No unseen rival identity or location enters inputs. Anonymous sound
bins use steps and gun events within 1100 and 2000 units and exclude
in-range friendly emissions. Neither perception nor intent established.

Static rays to three depths at three angles around this frozen marker
must clear from both report position and helper i. Project extrapolates
i's last eight ticks by 16 and 32 ticks horizontally. Lag uses the prior
increment, Peer a cyclic other helper, Reverse negates motion, Rotate
offsets the fan 90 degrees. These approximate future access only.
No future pose is used as a predictor.

Gate multiplies predicted pair contact by probabilities fit on training
contacts only. Yarn uses existing broader held development scores.
Exploratory compact logistic models use L2 penalty 4 and up to ten
damped Newton steps. Small uses spacing, readiness and ally state.
Geo adds motion, static rays and cue flags. Compact adds projected rays.
Track adds j's current weapon, HP trend, turn, visibility and alignment
with the same contact across two samples. Old_track shifts these back.
All comparisons except the specified primary are exploratory.

Contact requires gun HP exchanged with the attacker. Clean adds joint
survival to Counter. Trade requires the original attacker killing j by
gun then i killing that attacker by gun and surviving the tick. Collapse
means j dies followed by i by any cause, possibly overlapping a trade.
Win_fight requires i or j to kill the attacker by gun before either dies.
Late adds more than 32 ticks before counter and no shot through tick 16.
Horizon is 128 ticks after pause or round end. Advantage sums Win_fight
and Trade minus Collapse. Won refers to the helper's side in the round.

Positive score gain means lower Brier. Alerts take earliest threshold
crossing per round then highest score. Lead is median seconds among hits.
Pick compares one predicted helper per injury against nearest to j.
Safer ranks trade minus collapse probability. Event counts any eligible
helper. No evidence of a causal benefit from selecting a different player.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import closest, events, first
from cedarviewlink16 import conditional
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso, unit


def sample():
    d = development()[0]
    z = read()
    with np.load(OUT / "yarnview-local.npz") as f:
        rows = np.flatnonzero(f["age"] == 16)
        ix = rows[~(f["seen"][rows] | f["prev_seen"][rows] | f["older_seen"][rows])]
        fields = ("r", "e", "i", "j", "tick", "clock", "answer", "lag", "fire", "death", "outgoing", "counter")
        w = {key: f[key][ix] for key in fields}
    screen = z["x"][w["e"], z["off"].searchsorted(16)]
    live = (screen[:, :, 5] > 0).all(1) & ~screen[:, 0, 13].astype(bool)
    t = {key: value[live] for key, value in w.items()}
    t["index"] = ix[live]
    r, e, i, j, clock = [t[key] for key in ("r", "e", "i", "j", "clock")]
    np.testing.assert_array_equal(z["tick"][e] + 16, clock)
    assert (np.minimum.reduce([t[k] for k in ("lag", "fire", "outgoing", "death")]) > 16).all()
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        idx = f["ep"].searchsorted(e)
        np.testing.assert_array_equal(f["ep"][idx], e)
        mask = f["visible"][2:5, idx].transpose(1, 0, 2, 3)
    k = np.arange(len(i))
    assert not mask[k, :, i].any()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(f["ep"][idx], e)
        cues = f["sound"][idx, :, :, :6]
        shots = f["shots"][idx, :, :6]
    assert not shots[k, i].any()
    pos = z["x"][e[:, None], z["off"].searchsorted([0, 8, 16])]
    assert (pos[:, :, :, 5] > 0).all()
    exposed = mask[k, :, j].any(-1)
    # Last estimated sight within the latest three poses. If none, probe
    # along current allied gaze only. Never identify the true attacker.
    last = 2 - exposed[:, ::-1].argmax(1)
    slot, observed, features = closest(pos[k, last], mask[k, last, j], j)
    reported = pos[k, last, j]
    origin = eye(reported)
    marker = np.where((slot >= 0)[:, None], torso(observed), origin + 600 * gaze(reported))
    t.update(
        known=slot >= 0,
        now=exposed[:, 2],
        age=8 * (2 - last),
        origin=origin,
        aim=marker,
        steps=cues[k, i, 0, 4:].any(1),
        loud=cues[k, i, 1, 4:].any(1),
        ally_shot=shots[k, j, 4:].sum(1) > 0,
    )
    extra = tracking(t, pos, shots, mask[k, :, j], features)
    # Build targets separately. Death and event attribution are not state.
    ev, fall, killer, gun = events(d, z)
    src = z["i"][e]
    deadline = clock + 128
    di, dj, da = fall[r, i], fall[r, j], fall[r, src]
    assert (fall[r] > clock[:, None]).all()
    t["yarn"] = t["counter"].copy()
    for name in ("answer", "fire", "lag", "outgoing", "death"):
        t[name] = np.where(t[name] <= 144, t[name] - 16, 999)
    who = killer[r, src]
    death = da <= deadline
    paid = (dj <= deadline) & gun[r, j] & (killer[r, j] == src)
    tagged = death & gun[r, src] & (who == i) & (di > da)
    t["wait"] = np.where(tagged, da - clock, 999)
    t["victim_death"] = np.where(dj <= deadline, dj - clock, 999)
    t["from_src"] = np.full(len(e), 999)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for b in k:
        _, when, a, v, g, kind, hp = ev[lo[b] : hi[b]].T
        take = (
            (when > clock[b]) & (when <= deadline[b]) & (a == src[b]) & (v == i[b]) & (g == 1) & (kind == 0) & (hp > 0)
        )
        t["from_src"][b] = (when[take] - clock[b]).min(initial=999)
        sent = (
            (when > clock[b]) & (when <= deadline[b]) & (a == i[b]) & (v == src[b]) & (g == 1) & (kind == 0) & (hp > 0)
        )
        assert t["answer"][b] == (when[sent] - clock[b]).min(initial=999)
    t["link_time"] = np.minimum(t["from_src"], t["answer"])
    damage = np.minimum(t["lag"], t["death"])
    counter = t["answer"] < damage

    victim_lost = dj <= deadline
    helper_lost = di <= deadline
    trade = tagged & paid & (dj < da)
    ally_killed = (da <= deadline) & gun[r, src] & ((who == i) | (who == j)) & (da < np.minimum(di, dj))
    collapse = helper_lost & victim_lost & (dj < di)
    y = dict(
        counter=counter,
        clean=counter & ~helper_lost & ~victim_lost,
        contact=t["link_time"] < 999,
        trade=trade,
        collapse=collapse,
        win_fight=ally_killed,
        exposed=helper_lost,
        ally_loss=victim_lost,
        late=counter & (t["answer"] > 32) & (t["fire"] > 16),
        won=d.win.to_numpy()[r] == (i < 5),
    )
    y["advantage"] = ally_killed.astype(float) + trade - collapse
    t.update(y)
    return d, t, pos, cues, shots, features, extra


def probes(d, t, pos, alt):
    i = t["i"]
    n = len(i)
    row = np.arange(n)
    now, prev, old = (eye(pos[row, b, i]) for b in (2, 1, 0))
    move = now - prev
    lag = prev - old
    other = eye(pos[row, 2, alt]) - eye(pos[row, 1, alt])
    for v in (move, lag, other):
        v[:, 2] = 0
    start = np.stack(
        [
            now,
            now + 2 * move,
            now + 4 * move,
            now - 2 * move,
            now - 4 * move,
            now + 2 * lag,
            now + 4 * lag,
            now + 2 * other,
            now + 4 * other,
        ],
        1,
    )
    origin = t["origin"]
    radius = np.linalg.norm(t["aim"] - origin, axis=1).clip(180, 1500)
    heading = unit(t["aim"] - origin)
    side = unit(np.c_[-heading[:, 1], heading[:, 0], np.zeros(n)])
    theta = np.deg2rad([-12, 0, 12, 78, 90, 102])
    axis = heading[:, None] * np.cos(theta)[None, :, None] + side[:, None] * np.sin(theta)[None, :, None]
    targets = (
        origin[:, None, None, :]
        + axis[:, :, None, :] * radius[:, None, None, None] * np.array([0.5, 1, 1.5])[None, None, :, None]
    )
    targets = targets.reshape(n, 18, 3)
    lanes = np.zeros((n, 9, 18), bool)
    valid = np.zeros((n, 2), bool)
    for name, index in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        dest = targets[index].reshape(-1, 3)
        common = clear(scene, np.repeat(origin[index], 18, 0), dest)
        for b in range(9):
            lanes[index, b] = (common & clear(scene, np.repeat(start[index, b], 18, 0), dest)).reshape(-1, 18)
        for b in range(2):
            ok = np.ones(len(index), bool)
            moving = np.linalg.norm(move[index], axis=1) > 0.01
            for depth in (0, 24, 48):
                source = now[index[moving]].copy()
                source[:, 2] -= depth
                ok[moving] &= clear(scene, source, source + move[index[moving]] * (2 + 2 * b))
            valid[index, b] = ok
        del mesh, scene, tri
    err = angle(np.repeat(gaze(pos[row, 2, i]), 18, 0), (targets - now[:, None]).reshape(-1, 3)).reshape(n, 18)
    return lanes, err, valid


def design(d, t, pos, cues, shots, features):
    i, j = t["i"], t["j"]
    row = np.arange(len(i))
    slot = np.arange(10)
    side = slot // 5 == i[:, None] // 5
    peer = side & (slot != i[:, None]) & (slot != j[:, None])
    alt = np.where(peer, (slot - i[:, None]) % 5, 10).argmin(1)
    lanes, err, valid = probes(d, t, pos, alt)
    p, prev, old = (pos[row, k, i] for k in (2, 1, 0))
    mate = pos[row, 2, j]

    def norm(x):
        return np.linalg.norm(x, axis=1)

    aim = t["aim"]
    gap = norm(eye(p) - eye(mate))
    radius = norm(eye(p) - aim)
    error = angle(gaze(p), aim - eye(p))
    close = np.exp(-gap / 500)
    ready = (p[:, 8] > 0) & (p[:, 9] == 0) & (p[:, 14] <= 0)
    angle0 = angle(gaze(mate), aim - eye(mate))
    team = pos[:, 2]
    t.update(
        gap=gap,
        error=error,
        ready=ready,
        valid=valid.all(1),
        arc=lanes[:, 0, :9].mean(1),
        arc16=lanes[:, 1, :9].mean(1),
        arc32=lanes[:, 2, :9].mean(1),
    )
    t["opens"] = (t["arc"] == 0) & (t["arc16"] > 0)
    t["closes"] = (t["arc"] > 0) & (t["arc16"] == 0)
    state = np.c_[
        np.ones(len(i)),
        i < 5,
        p[:, 5:8] / [100, 100, 5000],
        mate[:, 5:8] / [100, 100, 5000],
        ready,
        p[:, 8].clip(0, 30) / 30,
        p[:, 9:12],
        p[:, 14] > 0,
        mate[:, 14] > 0,
        mate[:, 5] < pos[row, 0, j, 5],
        (team[:, :, 5] * side).sum(1) / 500,
        (team[:, :, 7] * side).sum(1) / 25000,
        gap / 1000,
        close,
        close**2,
        error / 100,
        np.exp(-error / 12),
        radius / 1000,
        angle0 / 100,
        t["known"],
        t["now"],
        t["age"] / 16,
        features,
    ]

    def motion(p, q):
        move = eye(p) - eye(q)
        delta = angle(gaze(q), aim - eye(q)) - angle(gaze(p), aim - eye(q))
        return np.c_[
            norm(move) / 32,
            delta / 60,
            delta > 8,
            delta < -8,
            (move * unit(aim - eye(q))).sum(1) / 32,
            (move * gaze(q)).sum(1) / 32,
            angle(gaze(q), gaze(p)) / 60,
            (norm(aim - eye(q)) - norm(aim - eye(p))) / 32,
        ]

    def pulse(v):
        flags = v.reshape(len(i), 4)
        return np.c_[flags, flags * close[:, None], flags * (error[:, None] < 15), flags * t["known"][:, None]]

    movement = np.c_[
        motion(p, prev),
        motion(prev, old),
        motion(mate, pos[row, 1, j]),
        motion(pos[row, 1, j], pos[row, 0, j]),
        (norm(eye(prev) - eye(old)) - norm(eye(p) - eye(prev))) / 32,
    ]
    friendly = np.c_[
        shots[row, j, 2:6],
        (shots[:, :, 2:6] * peer[:, :, None]).sum(1),
        cues[row, j, :, 4:6].reshape(len(i), 4),
        (cues[:, :, :, 4:6] * peer[:, :, None, None]).sum(1).reshape(len(i), 4),
    ]
    blocks = [state]
    forms = dict(state=np.arange(state.shape[1]))

    def add(name, base, x):
        k = sum(z.shape[1] for z in blocks)
        forms[name] = np.r_[forms[base], k : k + x.shape[1]]
        blocks.append(x)

    add("motion", "state", movement)
    add("friendly", "motion", friendly)
    add("cue", "friendly", pulse(cues[row, i, :, 4:6]))
    add("lag_cue", "friendly", pulse(cues[row, i, :, 2:4]))
    add("peer_cue", "friendly", pulse(cues[row, alt, :, 4:6]))

    def access(b, offset=0):
        view = lanes[:, b, offset : offset + 9]
        mass = view.mean(1)
        align = (view * np.exp(-err[:, offset : offset + 9] / 15)).max(1)
        return np.c_[mass, view.any(1), align, mass * ready, mass * t["known"], mass * close, align * ready]

    add("static", "cue", access(0))
    add("turned", "cue", access(0, 9))
    for model, b in [("project", 1), ("reverse", 3), ("lag", 5), ("peer", 7)]:
        add(model, "static", np.c_[access(b), access(b + 1)])
    add("rotate", "turned", np.c_[access(1, 9), access(2, 9)])
    add(
        "blocked",
        "static",
        np.c_[np.where(valid[:, 0, None], access(1), access(0)), np.where(valid[:, 1, None], access(2), access(0))],
    )
    return np.column_stack(blocks), forms


def compact(d, t, pos, shots, cues, extra):
    """Exploratory small logistic models, fixed L2 and no tuning."""
    from exactbridge16 import partners

    i, j = t["i"], t["j"]
    row = np.arange(len(i))
    x = pos[row, 2, i]
    mate = pos[row, 2, j]
    prev = pos[row, 1, i]
    gap = t["gap"]
    hp = mate[:, 5] / 100
    ready = (mate[:, 8] > 0) & (mate[:, 9] == 0) & (mate[:, 14] <= 0)
    distance = np.log1p(gap / 180)
    delta = eye(x) - eye(prev)
    velocity = np.linalg.norm(delta, axis=1) / 32
    toward = (delta * unit(t["aim"] - eye(x))).sum(1) / 32
    error = t["error"]
    alt = np.where(
        (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != j[:, None]),
        (np.arange(10) - i[:, None] - 1) % 5,
        10,
    ).argmin(1)
    far = (x[:, 7] - mate[:, 7]) / 5000
    resources = np.c_[
        np.ones(len(i)),
        i < 5,
        hp,
        hp < 0.4,
        ready,
        mate[:, 7] / 5000,
        x[:, 5] / 100,
        t["ready"],
        far,
        distance,
        t["known"],
        t["now"],
        (mate[:, 5] < pos[row, 0, j, 5]),
        t["reported"],
        t["ally_shot"],
    ]
    motion = np.c_[
        np.log1p(error / 12),
        velocity,
        toward,
        (norm2(eye(mate) - eye(pos[row, 1, j])) / 32),
        np.log1p(norm2(eye(x) - t["aim"]) / 400),
        t["arc"],
    ]

    def sounds(v, k):
        return np.c_[cues[row, v, :, k : k + 2].any(2), shots[row, j, k : k + 2].sum(1) > 0]

    cue = sounds(i, 4)

    def arc(value):
        return np.c_[value, value > 0, value * np.exp(-error / 15)]

    def current(c):
        return np.c_[resources, motion, c]

    designs = dict(
        small=resources,
        geo=current(cue),
        compact=np.c_[current(cue), arc(t["arc16"]), t["arc32"]],
        lagged=np.c_[current(sounds(i, 2)), arc(t["arc16"]), t["arc32"]],
        wrong=np.c_[current(sounds(alt, 4)), arc(t["arc16"]), t["arc32"]],
        minimal=np.c_[resources, motion],
    )
    designs.update(track=np.c_[designs["compact"], extra[0]], old_track=np.c_[designs["compact"], extra[1]])
    labels = ("counter", "contact", "trade", "collapse", "clean", "win_fight", "ally_loss", "won")
    target = np.column_stack([t[name] for name in labels]).astype(float)
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[t["r"]]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, t["r"][ix], 0, "both", True))
    out = {}
    from scipy.special import expit

    for name, matrix in designs.items():
        y = target if name in ("compact", "geo", "small", "track", "old_track") else target[:, :2]
        pred = np.zeros(y.shape)
        for tr, te in splits:
            a = tr[g]
            train = matrix[a]
            observed = y[a]
            beta = np.zeros((train.shape[1], observed.shape[1]))
            base = observed.mean(0).clip(1e-5, 1 - 1e-5)
            beta[0] = np.log(base / (1 - base))
            penalty = np.eye(len(beta)) * 4
            penalty[0, 0] = 0
            for _ in range(10):
                prob = expit(train @ beta)
                grad = train.T @ (prob - observed) + penalty @ beta
                weights = prob * (1 - prob)
                hess = np.stack([train.T @ (train * w[:, None]) + penalty for w in weights.T])
                update = np.linalg.solve(hess, grad.T[:, :, None])[:, :, 0].T
                beta -= update / np.maximum(1, np.abs(update).max(0) / 2)
                if np.max(np.abs(update)) < 1e-6:
                    break
            pred[te[g]] = expit(matrix[te[g]] @ beta)
        out[name] = dict(zip(labels[: y.shape[1]], pred.T, strict=True))
    return out


def norm2(v):
    return np.linalg.norm(v, axis=1)


def solve():
    d, t, pos, cues, shots, features, extra = sample()
    t["reported"] = features[:, 3]
    x, forms = design(d, t, pos, cues, shots, features)
    keys = ("counter", "clean", "contact", "trade", "collapse", "win_fight", "exposed", "ally_loss", "late", "won")
    y = np.column_stack([t[k] for k in keys]).astype(float)
    raw = fit(d, t["r"], x, y, forms)
    p = {name: dict(zip(keys, values.T, strict=True)) for name, values in raw.items()}
    cond = conditional(d, t["r"], x, forms, y, t["contact"], ["project", "static", "state"])
    for name, scores in cond.items():
        p["gate_" + name] = {
            key: v * p[name]["contact"]
            for key, v in zip(keys, scores.T, strict=True)
            if key in ("counter", "clean", "trade", "late")
        }
    p.update(compact(d, t, pos, shots, cues, extra))
    return d, t, p


def score(d, t, p, rows):
    p["yarn"] = {"counter": t["yarn"]}
    selected = first(t["r"], t["clock"], -t["gap"])
    n = len(t["r"])
    scopes = dict(
        all=np.arange(n),
        first=selected,
        known=np.flatnonzero(t["known"]),
        gaze=np.flatnonzero(~t["known"]),
        valid=np.flatnonzero(t["valid"]),
    )
    for scope, k in scopes.items():
        boot = bootstrap(d, t["r"][k])
        for model, ref in [
            ("track", "compact"),
            ("track", "old_track"),
            ("compact", "yarn"),
            ("compact", "geo"),
            ("compact", "lagged"),
            ("compact", "wrong"),
            ("compact", "minimal"),
            ("compact", "small"),
            ("compact", "project"),
            ("project", "static"),
            ("project", "lag"),
            ("project", "peer"),
            ("project", "reverse"),
            ("project", "rotate"),
            ("project", "state"),
            ("project", "yarn"),
            ("blocked", "project"),
            ("blocked", "static"),
            ("gate_project", "project"),
            ("gate_project", "gate_static"),
            ("gate_project", "gate_state"),
            ("cue", "lag_cue"),
            ("cue", "peer_cue"),
            ("cue", "friendly"),
            ("motion", "state"),
        ]:
            if scope != "all" and ref not in ("static", "state", "gate_static", "yarn"):
                continue
            for label in (
                "counter",
                "clean",
                "contact",
                "trade",
                "collapse",
                "win_fight",
                "exposed",
                "ally_loss",
                "late",
                "won",
            ):
                if label not in p[model] or label not in p[ref]:
                    continue
                if scope != "all" and label not in ("counter", "contact", "trade", "collapse"):
                    continue
                a = (p[model][label][k] - t[label][k]) ** 2
                b = (p[ref][label][k] - t[label][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        label=label,
                        n=len(k),
                        rate=t[label][k].mean(),
                        model=model,
                        ref=ref,
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def alerts(d, t, p, rows):
    for label, cut, delay in (
        ("counter", 0.1, "answer"),
        ("counter", 0.15, "answer"),
        ("contact", 0.25, "link_time"),
        ("trade", 0.04, "wait"),
        ("late", 0.08, "answer"),
    ):
        for name in ("static", "project", "gate_project", "state", "compact", "geo", "yarn"):
            if label not in p[name]:
                continue
            est = p[name][label]
            ix = np.flatnonzero(est >= cut)
            if len(ix) < 10:
                continue
            k = ix[first(t["r"][ix], t["clock"][ix], est[ix])]
            hits = k[t[label][k]]
            lag = t[delay][hits]
            rows.append(
                dict(
                    test="alert",
                    model=name,
                    label=label,
                    n=len(k),
                    rate=len(hits) / len(k),
                    cut=cut,
                    a=len(hits),
                    b=est[k].mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    early=(t["fire"][hits] > 32).sum(),
                    won=t["won"][k].mean(),
                    **bootstrap(d, t["r"][k])(t[label][k] - est[k]),
                )
            )
            if name == "project" and label == "counter" and cut == 0.1:
                for flag in (True, False):
                    examples = k[(t[label][k] == flag) & (t["fire"][k] > 32) & (t["link_time"][k] > 32)]
                    if len(examples):
                        b = examples[np.argmax(est[examples])]
                        print(
                            t["index"][b],
                            est[b],
                            *[
                                str(q) + "=" + str(t[q][b])
                                for q in (
                                    "i",
                                    "j",
                                    "steps",
                                    "loud",
                                    "arc",
                                    "arc16",
                                    "fire",
                                    "answer",
                                    "wait",
                                    "victim_death",
                                    "death",
                                    "won",
                                )
                            ],
                        )


def description(d, t, p, rows):
    for name, flag in dict(
        all=t["r"] >= 0,
        opening=t["opens"],
        closing=t["closes"],
        blocked=(t["arc"] == 0) & (t["arc16"] == 0),
        maintained=(t["arc"] > 0) & (t["arc16"] > 0),
        counter=t["counter"],
        trade=t["trade"],
        collapse=t["collapse"],
        ally_loss=t["ally_loss"],
        contact=t["contact"],
    ).items():
        k = np.flatnonzero(flag)
        boot = bootstrap(d, t["r"][k])
        for label in ("counter", "contact", "trade", "collapse", "clean", "win_fight", "won"):
            rate = t[label][k].mean()
            rows.append(
                dict(
                    test="outcome",
                    scope=name,
                    label=label,
                    n=len(k),
                    a=t[label][k].sum(),
                    rate=rate,
                    b=p["static"][label][k].mean(),
                    **boot(t[label][k] - p["static"][label][k]),
                )
            )


def tracking(t, pos, shots, mask, features):
    """Own teammate's gaze relative to contacts they could have seen."""
    j = t["j"]
    idx = np.arange(len(j))
    actors = []
    target = []
    for k in range(3):
        foe, body, parts = closest(pos[:, k], mask[:, k], j)
        actors.append(foe)
        target.append(torso(body))
    same = (actors[2] == actors[1]) & (actors[2] >= 0)
    now = pos[idx, 2, j]
    old = pos[idx, 1, j]
    hit = pos[idx, 0, j]

    def direction(v, k):
        return angle(gaze(v), target[k] - eye(v))

    theta = direction(now, 2)
    past = direction(old, 1)
    active = t["now"]
    motion = norm2(eye(now) - eye(old)) / 32
    shot = shots[idx, j, 4:6].sum(1) > 0
    hp = now[:, 5] / 100
    aligned = active & (theta <= 8)
    held = same & (theta <= 8) & (past <= 8)
    turned = angle(gaze(now), gaze(old))
    t.update(aligned=aligned, tracking=held, stable=same, continued=active & shot, ess_hp=hp, ally_speed=motion)
    additional = np.c_[
        active,
        aligned,
        held,
        same,
        shot,
        active * shot,
        hp * aligned,
        hp * shot,
        now[:, 8].clip(0, 30) / 30,
        now[:, 9:12],
        now[:, 14] > 0,
        old[:, 5] > now[:, 5],
        hit[:, 5] > old[:, 5],
        motion,
        turned / 60,
        (theta - past) * same / 45,
        (theta <= 4) & active,
        aligned * shot,
    ]
    older = (actors[1] == actors[0]) & (actors[1] >= 0)
    visible = actors[1] >= 0
    loc = visible & (past <= 8)
    shot0 = shots[idx, j, 3:5].sum(1) > 0
    stale = np.c_[
        visible,
        loc,
        older & loc & (direction(hit, 0) <= 8),
        older,
        shot0,
        visible * shot0,
        hp * loc,
        hp * shot0,
        old[:, 8].clip(0, 30) / 30,
        old[:, 9:12],
        old[:, 14] > 0,
        hit[:, 5] > old[:, 5],
        old[:, 5] > now[:, 5],
        norm2(eye(old) - eye(hit)) / 32,
        angle(gaze(old), gaze(hit)) / 60,
        (past - direction(hit, 0)) * older / 45,
        (past <= 4) & visible,
        loc * shot0,
    ]
    return additional, stale


def role_audit(d, t, p, rows):
    event, g = np.unique(t["e"], return_inverse=True)
    variants = dict(
        nearest=-t["gap"],
        yarn=p["yarn"]["counter"],
        projection=p["project"]["counter"],
        fighter=p["compact"]["trade"],
        safer=p["compact"]["trade"] - p["compact"]["collapse"],
    )
    choices = {name: first(g, np.zeros(len(g)), score) for name, score in variants.items()}
    primary = choices["projection"]
    chosen = np.bincount(g) >= 2
    ref = choices["nearest"][chosen]
    boot = bootstrap(d, t["r"][ref])
    for name, picks in choices.items():
        k = picks[chosen]
        for label in ("counter", "trade", "collapse", "clean", "contact", "advantage"):
            a = t[label][k].astype(float)
            b = t[label][ref].astype(float)
            rows.append(
                dict(
                    test="pick",
                    scope="multiple",
                    model=name,
                    label=label,
                    ref="nearest",
                    n=len(a),
                    differ=(k != ref).sum(),
                    a=a.mean(),
                    b=b.mean(),
                    **boot(a - b),
                )
            )
    counts = np.bincount(g)

    def ff(k):
        return np.bincount(g, t[k]) > 0

    # Count eligible helpers only, one record per injury.
    for name, sel in dict(
        all=counts >= 1,
        multi=counts >= 2,
        seen=t["now"][primary],
        lost=t["known"][primary] & ~t["now"][primary],
        no_marker=~t["known"][primary],
        injured_dies=t["ally_loss"][primary],
        trade_and_loss=ff("trade") & ff("collapse"),
    ).items():
        if not sel.any():
            continue
        boot = bootstrap(d, t["r"][primary[sel]])
        for key in ("contact", "counter", "trade", "collapse", "clean", "ally_loss", "won"):
            value = ff(key)[sel]
            rows.append(
                dict(
                    test="event",
                    scope=name,
                    label=key,
                    n=len(value),
                    a=value.sum(),
                    rate=value.mean(),
                    **boot(value.astype(float)),
                )
            )
    # First eligible injury per round, nearest quiet helper representative.
    unique = first(t["r"], t["clock"], -t["gap"])
    for key, sel in dict(
        aligned=t["aligned"],
        unaligned=t["now"] & ~t["aligned"],
        tracking=t["tracking"],
        not_tracking=t["stable"] & ~t["tracking"],
        continuing=t["continued"],
        silent=t["now"] & ~t["ally_shot"],
    ).items():
        k = unique[sel[unique]]
        if len(k) < 10:
            continue
        boot = bootstrap(d, t["r"][k])
        for label in ("win_fight", "ally_loss", "collapse", "trade", "won"):
            obs = t[label][k]
            baseline = p["compact"][label][k]
            rows.append(
                dict(
                    test="first",
                    scope=key,
                    label=label,
                    n=len(k),
                    a=obs.sum(),
                    rate=obs.mean(),
                    b=baseline.mean(),
                    **boot(obs - baseline),
                )
            )


def main():
    d, t, p = solve()
    rows = []
    score(d, t, p, rows)
    alerts(d, t, p, rows)
    description(d, t, p, rows)
    role_audit(d, t, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "balsaview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()

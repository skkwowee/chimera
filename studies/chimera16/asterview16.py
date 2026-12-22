"""Aster. Support after a C4 carrier dies with the bomb, development only.

The fixed primary endpoint is a living T other than the dead carrier
dealing firearm HP to that carrier's killer by +192 ticks, strictly
before any logged C4 reacquisition. Score all eligible carrier deaths
and all survivors including bystanders. Deaths without a known CT killer,
same-tick replies, and short rounds without the required event remain
negative. Compare the summed marginal Brier of the friendly cue and gaze
model against movement and distance. No opponent identity, position or
future pickup enters a forecast. The primary comparison is Joint minus
Base in predictive quality. Other tests are exploratory.

The marker is the carrier's last living pose at tick -1. Timing uses
64 ticks per second and stops at round end. Fast requires Help by +64.
Late requires Help at +64 or later without an earlier personal shot,
gun HP exchange or death through +63. Open requires Help and no shot
through +32. Kill counts killing the killer with a gun by +128 before
pickup. Alive and Safe require Help and survival through +192, Safe
also no incoming gun HP. Clear requires Help and pickup by +320, Self
when helper picks up and Escort when a different teammate does. Respond
and Cross count personal fire and firearm HP against anyone before
pickup by +192. Pair ignores pickup order. A trade can fail to save
the round. No causal claim or actual intent is inferred.

Base includes roster sizes, clock, friendly equipment, movement,
individual and carrier shot history and straight and routed access.
Cue adds anonymous in-range potential gun and step pulses in 125ms
bins excluding bins with another friendly emitter. Distances use
interpolated positions and 2000 and 1100 unit proxies. These are
estimates, not proof of hearing. Joint adds static wall probes from
the carrier and teammate to plausible nav cells weighted by carrier
facing. Ignore smoke, flash, penetration and actual enemy positions.
Plain omits facing. Lag and Before use half-second older carrier and
candidate orientations respectively. Peer cycles sounds, Old shifts
them back half a second. Compact adds proximity and readiness
interactions and map openness to Base. Cone adds shared sight weighted
more narrowly if the carrier fired in the last half second. Assign and
Rewind substitute a cyclic surviving teammate's orientation and the
older carrier heading. Log uses logistic regression. Flow predicts shot
or support then support given that branch. Mix marginalizes across
pickup by Cut ticks or no pickup using only training labels. Full
is direct with the same additional pooled teammate features.

Held fits exclude teams, tournament and map. Slot losses sum over
all living Ts. Picks give fractional ties and ranks use lowest slot.
Calls choose earliest threshold crossing per round. Multiple requires
at least two survivors, Quiet restricts candidates to those not firing
in ticks -31..0 and Ready also requires clip, no reload and stable HP.
Lead reports median seconds to success. Delayed counts at least a
second, First adds no personal shot through tick 63. Gain is observed
minus predicted in Calls and improvement in other tests. Pointwise
intervals bootstrap series holding forecasts fixed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import eye, gaze, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def load():
    d = development()[0]
    with np.load(OUT / "recovergrid-local.npz") as z:
        t = {k: z[k] for k in ("r", "tick", "clock", "who", "x", "wait", "picker")}
    with np.load(OUT / "recoverfield-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(t[k], f[k])
        t.update(route=f["route"][:, :, :5], line=f["line"][:, :, :5])
    x = t["x"]
    live = x[:, -1, :5, 5] > 0
    e, i = np.where(live)
    slot = np.full(live.shape, -1)
    slot[e, i] = np.arange(len(e))
    order = (i[:, None] + np.arange(1, 6)) % 5
    alt = order[np.arange(len(e)), live[e[:, None], order].argmax(1)]
    peer = slot[e, alt]
    assert (peer >= 0).all()
    assert np.all(x[e, :, i, 5] > 0)
    t.update(live=live, e=e, i=i, slot=slot, peer=peer)
    return d, t


def events(t):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    n = len(t["r"])
    times = {k: np.full((n, 5), 999) for k in ["hurt", "fire", "cover", "frag", "trade", "death", "deal", "return"]}
    pulses = np.zeros((n, 5, 2, 8), bool)
    shots = np.zeros((n, 5, 2))
    status = np.zeros((n, 3), bool)
    team = np.arange(5)
    for k, r in enumerate(t["r"]):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, amount = raw[lo:hi].T
        dt = tick - t["tick"][k]
        who = t["who"][k]
        fatal = (dt == 0) & (kind == 1) & (j == who)
        assert fatal.sum() == 1
        killer = i[fatal][0]
        attack = killer >= 5
        hit = (kind == 0) & (gun == 1) & (amount > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        issued = (kind == 2) & (gun == 1) & (i >= 0)
        friendly = (i >= 0) & (i < 5)
        after = (dt > 0) & (dt <= 320)
        status[k] = [attack, attack & (gun[fatal][0] == 1), ((dt == 0) & hit & friendly & (j == killer) & attack).any()]
        for key, flag, player in [
            ("hurt", hit & (j < 5), j),
            ("fire", issued & friendly, i),
            ("deal", hit & friendly, i),
            ("cover", hit & friendly & (j == killer) & attack, i),
            ("frag", (kind == 1) & friendly & (j >= 5) & (gun == 1), i),
            ("trade", (kind == 1) & friendly & (j == killer) & attack & (gun == 1), i),
            ("death", (kind == 1) & (j >= 0) & (j < 5), j),
            ("return", hit & (i == killer) & attack & (j < 5), j),
        ]:
            flag = flag & after
            np.minimum.at(times[key][k], player[flag], dt[flag])
        # Only anonymous local pulse flags and friendly shot counts survive.
        prior = (dt <= 0) & (dt > -64)
        own = prior & issued & friendly
        np.add.at(shots[k], (i[own], -dt[own] // 32), 1)
        use = prior & ((kind == 3) | issued) & (i >= 0)
        a = -dt[use]
        src = i[use]
        step = (kind[use] == 3).astype(int)
        knots = np.array([0, 1, 32, 64])
        high = np.maximum(1, np.searchsorted(knots, a))
        f = ((a - knots[high - 1]) / (knots[high] - knots[high - 1]))[:, None, None]
        pose = t["x"][k, ::-1, :, :3]
        position = (1 - f) * pose[high - 1] + f * pose[high]
        dist = norm(position[:, :5] - position[np.arange(len(src)), src, None])
        near = (dist <= np.where(step, 1100, 2000)[:, None]) & (team != src[:, None])
        event, observer = np.where(near)
        bits = np.zeros((2, 5, 2, 8), bool)
        bits[(src[event] < 5).astype(int), observer, step[event], a[event] // 8] = True
        pulses[k] = bits[0] & ~bits[1]
    e, i = t["e"], t["i"]
    t.update(shots=shots, pulse=pulses, status=status, times=times)

    def get(key):
        return times[key][e, i]

    wait = np.where(t["wait"] > 0, t["wait"], 999)[e]
    picker = t["picker"][e] == i
    recovered = wait <= 320
    hit = get("cover")
    helper = (hit <= 192) & (hit < wait)
    trade = (get("trade") <= 128) & (get("trade") < wait)
    active = np.minimum.reduce([get(k) for k in ["fire", "hurt", "deal", "death"]])
    return dict(
        help=helper,
        fast=helper & (hit <= 64),
        late=helper & (hit >= 64) & (active >= 64),
        kill=trade,
        alive=helper & (get("death") > 192),
        winrace=helper & (hit < get("return")),
        safe=helper & (get("hurt") > 192) & (get("death") > 192),
        escort=helper & recovered & ~picker,
        self=helper & recovered & picker,
        clear=helper & recovered,
        fetch=picker & recovered,
        cross=(get("deal") <= 192) & (get("deal") < wait),
        risk=(get("hurt") <= 192) & (get("hurt") < wait),
        respond=(get("fire") <= 192) & (get("fire") < wait),
        pair=(hit <= 192),
        timed=helper & (hit > 32),
        open=helper & (get("fire") > 32),
    )


def baseline(t):
    x = t["x"]
    e, i = t["e"], t["i"]
    j = t["who"][e]
    live = t["live"]
    body = x[e, -1, i]
    last = x[e, -2, j]
    start = x[e, 1, i]
    dv = body[:, :3] - start[:, :3]
    older = start[:, :3] - x[e, 0, i, :3]
    close = t["line"][e, -1, i]
    path = t["route"][e, -1, i]
    recent = (t["line"][e, 1, i] - close) / 125
    earlier = (t["line"][e, 0, i] - t["line"][e, 1, i]) / 125
    peers = np.where(live, t["route"][:, -1], np.inf)
    order = np.argsort(np.argsort(peers, axis=1), axis=1)
    facing = unit(eye(last) - eye(body))
    angle = (gaze(body) * facing).sum(1)
    armed = (body[:, 8] > 0) & (body[:, 9] == 0)
    active = t["shots"][e, i]
    time = t["clock"][e] / 100
    proximity = np.exp(-path / 600)
    base = np.c_[
        np.ones(len(e)) * 2,
        time,
        time**2,
        live.sum(1)[e],
        (x[e, -1, 5:, 5] > 0).sum(1),  # public remaining CT count
        body[:, 5] / 100,
        body[:, 6] / 100,
        body[:, 7] / 5000,
        body[:, 8].clip(0, 30) / 30,
        armed,
        body[:, 10],
        body[:, 11],
        norm(dv) / 125,
        norm(older) / 125,
        (dv * gaze(body)).sum(1) / 125,
        recent,
        earlier,
        np.log1p(close) / 4,
        np.exp(-close / 500),
        np.exp(-close / 180),
        np.log1p(path) / 4,
        proximity,
        order[e, i],
        order[e, i] == 0,
        order[e, i] == 1,
        angle,
        angle > 0.92,
        angle * proximity,
        proximity * armed,
        proximity * recent,
        active.clip(0, 6) / 6,
        active > 0,
        active[:, 0] * proximity / 4,
        t["shots"][e, j].clip(0, 6) / 6,
        t["shots"][e, j] > 0,
        (x[e, 1, i, 5] - body[:, 5]) / 100,
        last[:, 7] / 5000,
    ]
    t.update(near=close, rank=order[e, i], path=path, armed=armed)
    return base


def sound(t):
    e, i = t["e"], t["i"]
    bits = t["pulse"]
    live = t["live"]
    counts = bits.reshape(len(live), 5, 2, 2, 4).sum(-1)
    group = (counts * live[:, :, None, None]).sum(1)
    state = group[e].reshape(len(i), 4) / 5

    def view(source):
        n = source.sum(-1)
        current = n[:, 0]
        return np.c_[n / 4, n > 0, source[:, :, 0], current * np.exp(-t["path"] / 600) / 4, current * t["armed"] / 4]

    a = bits[e, i]
    wrong = a[t["peer"]]

    def extract(v, start):
        return view(v[:, :, start : start + 4])

    return dict(
        team=state,
        actual=extract(a, 0),
        old=extract(a, 4),
        peer=extract(wrong, 0),
        gun=view(a[:, 0:1, :4]),
        step=view(a[:, 1:, :4]),
    )


def geometry(d, t):
    n = len(t["r"])
    x = t["x"]
    e, i = t["e"], t["i"]
    peer = t["peer"]
    j = t["who"]
    body = x[e, -1, i]
    carrier = x[np.arange(n), -2, j]
    start = x[e, 1, i]
    past = eye(start)
    now = eye(body)
    face = gaze(body)
    prior = gaze(start)
    prior_ally = gaze(x[np.arange(n), 1, j])
    aim = gaze(carrier)
    origin = eye(carrier)
    blocks = {}
    for name, episodes in d.iloc[t["r"]].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        keep = np.unique(np.floor(tree.data / [120, 120, 90]), axis=0, return_index=True)[1]
        pts = tree.data[keep].copy()
        pts[:, 2] += 54
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        index = np.flatnonzero(np.isin(e, episodes))
        for a in np.array_split(index, max(1, len(index) // 100)):
            g = e[a]
            p = origin[g]
            diff = pts[None] - p[:, None]
            gap = norm(diff)
            direction = unit(diff)
            shown = line(scene, p, pts)
            positions = now[a]
            v = unit(pts[None] - positions[:, None])
            initial = line(scene, positions, pts)
            aligned = (face[a, None] * v).sum(2)
            shared = initial & shown
            base = np.where((gap > 90) & (gap < 2700), np.exp(-gap / 1400), 0.0)
            access = base * (0.04 + 0.96 * shown)
            fwd = positions - past[a]
            fwd[:, 2] = 0
            fwd *= np.minimum(1.0, 125 / norm(fwd).clip(1))[:, None]
            for code, look in [("lane", aim[g]), ("back", -aim[g]), ("lag", prior_ally[g])]:
                axis = (direction * look[:, None]).sum(2)
                area = access * np.exp(5 * (axis - 1))
                if code == "lane":
                    for key, bearing in [("facing", face[peer[a]]), ("before", prior[a])]:
                        vectors = (v * bearing[:, None]).sum(2)
                        put(blocks, key, a, weighted(area, initial, vectors), len(i))
                    for sign, key in [(1, "forward"), (-1, "reverse")]:
                        target = positions + sign * fwd
                        valid = clear(scene, positions, target)
                        target[~valid] = positions[~valid]
                        possible = line(scene, target, pts)
                        projected = (unit(pts[None] - target[:, None]) * face[a, None]).sum(2)
                        put(blocks, key, a, weighted(area, possible, projected), len(i))
                put(blocks, code, a, weighted(area, initial, aligned), len(i))
            for suffix, look, bearing in [
                ("cone", aim[g], aligned),
                ("rewind", prior_ally[g], aligned),
                ("assign", aim[g], (v * face[peer[a], None]).sum(2)),
            ]:
                axis = (direction * look[:, None]).sum(2)
                # Weight narrow and wide cones by whether the carrier had
                # actually fired in the preceding half second.
                fired = t["shots"][g, j[g], 0] > 0
                coeff = np.where(fired, 24.0, 2.0)
                sharpen = access * np.exp(coeff[:, None] * (axis - 1))
                values = weighted(sharpen, initial, bearing)
                gun = t["shots"][g, i[a], 0] > 0
                put(
                    blocks,
                    suffix,
                    a,
                    np.c_[
                        values, values[:, 3] * fired, values[:, 5] * gun, values[:, 3] * gun, values[:, 3] * fired * gun
                    ],
                    len(i),
                )
            put(blocks, "plain", a, weighted(access, initial, aligned), len(i))
            put(blocks, "blocked", a, weighted(base * (1.04 - shown), initial, aligned), len(i))
            put(
                blocks,
                "common",
                a,
                np.c_[
                    shown.mean(1),
                    initial.mean(1),
                    shared.mean(1),
                    (shown & (gap < 900)).sum(1) / 30,
                    (shared & (gap < 900)).sum(1) / 30,
                ],
                len(i),
            )
        del mesh, scene, tri
    return blocks


def put(bank, key, index, x, n):
    if key not in bank:
        bank[key] = np.zeros((n, x.shape[1]))
    bank[key][index] = x


def line(scene, origin, points):
    s, t = np.broadcast_arrays(origin[:, None], points[None])
    return clear(scene, s.reshape(-1, 3), t.reshape(-1, 3)).reshape(len(origin), -1)


def weighted(weight, shown, aligned):
    p = weight / weight.sum(1, keepdims=True).clip(min=1e-9)
    return np.stack(
        [
            (p * shown).sum(1),
            (p * aligned).sum(1),
            (p * shown * aligned).sum(1),
            (p * shown * (aligned > 0.92)).sum(1),
            (p * shown * (aligned > 0.985)).sum(1),
            (p * shown * (aligned > 0.998)).sum(1),
            (p * (aligned > 0.92)).sum(1),
        ],
        1,
    )


def inputs(d, t):
    b = dict(base=baseline(t), **sound(t), **geometry(d, t))
    e, i = t["e"], t["i"]
    j = t["who"][e]
    recent = t["shots"][e, i, 0] > 0
    fired = t["shots"][e, j, 0] > 0
    near = np.exp(-t["near"] / 500)
    path = np.exp(-t["path"] / 600)
    b["interaction"] = np.c_[
        near * fired,
        near * recent,
        path * fired,
        near * recent * fired,
        recent * fired,
        t["armed"] * near * fired,
        t["rank"] == 0,
        near * t["armed"],
        near**2,
    ]
    t.update(fired=fired, recent=recent)

    t["coverage"] = b["lane"][:, 3]
    t["opened"] = b["forward"][:, 3] - b["lane"][:, 3]
    cols = {}
    start = 0
    for k, v in b.items():
        cols[k] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    state = np.r_[cols["base"], cols["team"]]
    cue = np.r_[state, cols["actual"]]
    joint = np.r_[cue, cols["common"], cols["lane"]]
    forms = dict(
        base=cols["base"],
        team=state,
        cue=cue,
        joint=joint,
        access=np.r_[cue, cols["common"]],
        silent=np.r_[cols["base"], cols["common"], cols["lane"]],
    )
    for key in ["old", "peer", "gun", "step"]:
        forms[key] = np.r_[state, cols[key], cols["common"], cols["lane"]]
    for key in ["lag", "back", "plain", "blocked", "before", "facing"]:
        forms[key] = np.r_[forms["access"], cols[key]]
    for key in ["forward", "reverse"]:
        forms[key] = np.r_[joint, cols[key]]
    forms["compact"] = np.r_[cols["base"], cols["common"], cols["interaction"]]
    for suffix in ("cone", "assign", "rewind"):
        forms[suffix] = np.r_[forms["compact"], cols[suffix]]
    forms["extra"] = np.r_[joint, cols["interaction"], cols["cone"]]
    forms["narrow"] = np.r_[forms["compact"], cols["lane"]]
    return np.column_stack(list(b.values())) / 2, forms


def extra(d, t, x, forms, y, p):
    from cedarviewlink16 import conditional
    from exactbridge16 import partners
    from sklearn.linear_model import LogisticRegression

    e = t["e"]
    r = t["r"][e]
    tasks = ["help", "fast", "alive", "kill", "escort", "fetch", "respond", "timed", "late", "open"]
    # Explicit training-only shot branch; any same-tick hit without a
    # separately recorded personal shot counts in the bridge branch too.
    branch = y["respond"] | y["help"]
    target = np.column_stack([y[k] for k in ["help", "fast", "alive", "kill"]])
    estimates = fit(d, r, x, branch[:, None], forms)
    keys = ["base", "joint", "cone"]
    given = conditional(d, r, x, forms, target, branch, keys)
    for key in keys:
        p["flow_" + key] = dict(zip(["help", "fast", "alive", "kill"], (given[key] * estimates[key]).T, strict=True))
    for key in ["base", "joint", "compact", "cone", "assign", "rewind"]:
        z = x[:, forms[key]]
        probs = {k: np.zeros(len(e)) for k in tasks}
        for tr, te in partners(d, r, 0, "both", True):
            model = LogisticRegression(C=0.3, max_iter=200)
            for name in tasks:
                if name not in ("help", "fast", "respond") and key not in ("base", "cone"):
                    continue
                model.fit(z[tr], y[name][tr])
                probs[name][te] = model.predict_proba(z[te])[:, 1]
        p["log_" + key] = {k: v for k, v in probs.items() if v.any()}


def choose(t, prob, scope):
    score = matrix(t, prob)
    eligible = t["live"].copy()
    if scope in ("multiple", "quiet", "ready"):
        eligible &= eligible.sum(1, keepdims=True) >= 2
    if scope in ("quiet", "ready"):
        eligible &= t["shots"][:, :, 0] == 0
    if scope == "ready":
        eligible &= matrix(t, t["armed"]) > 0
        eligible &= t["x"][:, 1, :5, 5] == t["x"][:, -1, :5, 5]
    best = np.where(eligible, score, -np.inf).argmax(1)
    ix = np.flatnonzero(eligible.any(1))
    return ix, t["slot"][ix, best[ix]]


def alerts(d, t, y, p, rows):
    r = t["r"]
    e = t["e"]
    i = t["i"]
    lag = t["times"]["cover"][e, i]
    multi = t["live"].sum(1) > 1
    for task in ["help", "fast", "respond", "alive", "late"]:
        for name in ["base", "joint", "cone", "log_cone", "mix64"]:
            if task not in p[name]:
                continue
            for scope in ["all", "multiple", "quiet", "ready"]:
                if name == "mix64" and (task != "help" or scope != "all"):
                    continue
                if scope not in ("all", "quiet") and (task != "help" or name not in ("joint", "cone")):
                    continue
                scores = p[name][task]
                events, pick = choose(t, scores, scope)
                assert (pick >= 0).all()
                levels = dict(
                    help=[0, 0.3, 0.4, 0.5, 0.6],
                    fast=[0, 0.2, 0.3, 0.4],
                    respond=[0, 0.6, 0.75],
                    alive=[0, 0.3, 0.4],
                    late=[0, 0.15],
                )
                for cut in levels[task]:
                    if task != "help" and name in ["base", "joint"] and cut != 0:
                        continue
                    if scope not in ["all", "quiet"] and cut not in [0, 0.4]:
                        continue
                    chosen = pick[scores[pick] >= cut]
                    if len(chosen) < 15:
                        continue
                    # First qualifying drop across each round.
                    _, start = np.unique(r[e[chosen]], return_index=True)
                    j = chosen[start]
                    ix = e[j]
                    flag = y[task][j]
                    time = t["times"]["fire"][ix, i[j]] if task == "respond" else lag[j]
                    success = time[flag]
                    ci = bootstrap(d, r[ix])
                    rows.append(
                        dict(
                            test="call",
                            scope=scope,
                            task=task,
                            model=name,
                            cut=cut,
                            n=len(j),
                            events=flag.sum(),
                            actors=np.unique(r[events]).size,
                            value=flag.mean(),
                            base=scores[j].mean(),
                            false=(~flag).sum(),
                            lead=np.median(success) / 64 if len(success) else np.nan,
                            delayed=(success >= 64).sum(),
                            first=((t["times"]["fire"][ix, i[j]] >= 64) & flag).sum(),
                            multi=multi[ix].sum(),
                            quiet=(~t["recent"][j]).sum(),
                            won=d.win.to_numpy()[r[ix]].mean(),
                            others=matrix(t, y[task])[ix].any(1).sum(),
                            after=(y["pair"][j] & ~y["help"][j]).sum(),
                            **{
                                k: v[j].sum()
                                for k, v in y.items()
                                if k
                                in [
                                    "help",
                                    "fast",
                                    "late",
                                    "alive",
                                    "kill",
                                    "escort",
                                    "self",
                                    "fetch",
                                    "risk",
                                    "respond",
                                ]
                            },
                            **ci(flag - scores[j]),
                        )
                    )
                    if name == "cone" and scope == "multiple" and task == "help":
                        for ref, option in [
                            ("nearest", -t["near"]),
                            ("route", -t["path"]),
                            ("compact", p["compact"]["help"]),
                        ]:
                            other = t["slot"][ix, np.where(t["live"][ix], matrix(t, option)[ix], -np.inf).argmax(1)]
                            alt = y["help"][other]
                            rows.append(
                                dict(
                                    test="same",
                                    model=name,
                                    ref=ref,
                                    scope=scope,
                                    task=task,
                                    cut=cut,
                                    n=len(j),
                                    events=flag.sum(),
                                    actors=alt.sum(),
                                    value=flag.mean(),
                                    base=alt.mean(),
                                    differ=(j != other).sum(),
                                    **ci(flag.astype(float) - alt),
                                )
                            )
                    if name == "cone" and scope == "multiple" and task == "help" and cut == 0.4:
                        for tag, m in [
                            ("support", flag & y["escort"][j]),
                            ("self", flag & y["self"][j]),
                            ("clean", flag & y["late"][j]),
                            ("failure", ~flag & ~matrix(t, y["help"])[ix].any(1)),
                        ]:
                            options = j[m]
                            if not len(options):
                                continue
                            k = options[scores[options].argmax()]
                            f = e[k]
                            print(
                                tag,
                                "r,tick,carrier",
                                r[f],
                                t["tick"][f],
                                t["who"][f],
                                "pick,p",
                                i[k],
                                scores[k],
                                "rank",
                                t["rank"][k],
                                "recent",
                                t["recent"][k],
                                "shot,hit,trade,death",
                                *[t["times"][key][f, i[k]] for key in ["fire", "cover", "trade", "death"]],
                                "wait,picker",
                                t["wait"][f],
                                t["picker"][f],
                                "win",
                                d.win.iloc[r[f]],
                            )


def sensitivity(d, t, y, p, rows):
    r = t["r"]
    m = t["live"].sum(1) > 1
    active = t["shots"][np.arange(len(r)), t["who"], 0] > 0
    immediate = t["status"][:, 1] & ~t["status"][:, 2]
    for label, scope in dict(
        multiple=m,
        uncontested=immediate,
        carrier_active=active,
        carrier_idle=~active,
        team_idle=m & ~((t["shots"][:, :, 0] > 0) & t["live"]).any(1),
        first=np.isin(np.arange(len(r)), np.unique(r, return_index=True)[1]),
    ).items():
        ix = np.flatnonzero(scope)
        ci = bootstrap(d, r[ix])
        for task in ["fast", "help"]:
            for a, b in [("cone", "compact"), ("cone", "assign"), ("cone", "rewind"), ("joint", "base")]:
                truth = matrix(t, y[task])[ix]

                def error(k, ix=ix, task=task, truth=truth):
                    return ((matrix(t, p[k][task])[ix] - truth) ** 2).sum(1)

                val = error(a)
                ref = error(b)
                rows.append(
                    dict(
                        test="slice",
                        scope=label,
                        task=task,
                        model=a,
                        ref=b,
                        n=len(ix),
                        events=truth.any(1).sum(),
                        value=val.mean(),
                        base=ref.mean(),
                        **ci(ref - val),
                    )
                )


def compare(d, t, y, p, rows):
    # Compare only the actors that would be selected BEFORE seeing outcomes.
    for label in ["multiple", "quiet", "ready"]:
        for task in ["help", "fast", "alive"]:
            ix, chosen = choose(t, p["cone"][task], label)
            ci = bootstrap(d, t["r"][ix])
            for ref, v in {
                "route": -t["path"],
                "near": -t["near"],
                "base": p["base"][task],
                "compact": p["compact"][task],
                "assign": p["assign"][task],
            }.items():
                _, other = choose(t, v, label)
                hit = y[task][chosen]
                alt = y[task][other]
                rows.append(
                    dict(
                        test="rank",
                        scope=label,
                        task=task,
                        model="cone",
                        ref=ref,
                        n=len(ix),
                        events=hit.sum(),
                        actors=alt.sum(),
                        value=hit.mean(),
                        base=alt.mean(),
                        differ=(chosen != other).sum(),
                        **ci(hit.astype(float) - alt),
                    )
                )


def matrix(t, v):
    return np.where(t["live"], v[t["slot"]], 0.0)


def score(d, t, y, p):
    r = t["r"]
    live = t["live"]
    multi = live.sum(1) >= 2
    first = np.unique(r, return_index=True)[1]
    rows = []
    comparisons = [
        ("joint", "base"),
        ("joint", "cue"),
        ("joint", "access"),
        ("joint", "silent"),
        ("joint", "plain"),
        ("joint", "lag"),
        ("joint", "back"),
        ("joint", "facing"),
        ("joint", "before"),
        ("plain", "blocked"),
        ("joint", "peer"),
        ("joint", "old"),
        ("joint", "gun"),
        ("joint", "step"),
        ("forward", "joint"),
        ("forward", "reverse"),
        ("cue", "team"),
    ]
    comparisons += [
        ("cone", "compact"),
        ("cone", "narrow"),
        ("cone", "assign"),
        ("cone", "rewind"),
        ("extra", "joint"),
        ("log_cone", "log_compact"),
        ("log_cone", "log_assign"),
        ("log_cone", "log_rewind"),
        ("log_cone", "log_base"),
        ("log_cone", "cone"),
        ("log_joint", "log_base"),
        ("flow_joint", "joint"),
        ("flow_cone", "cone"),
        ("flow_base", "base"),
    ]
    for scope, ix in dict(
        all=np.arange(len(r)),
        multiple=np.flatnonzero(multi),
        first=first,
        quiet=np.flatnonzero(multi & ~((t["shots"][:, :, 0] > 0) & live).any(1)),
    ).items():
        ci = bootstrap(d, r[ix])
        for task, v in y.items():
            if scope != "all" and task not in ["help", "alive", "escort", "fetch"]:
                continue
            actual = matrix(t, v)[ix]
            loss = {}
            hit = {}
            for k, s in p.items():
                if task not in s:
                    continue
                prob = matrix(t, s[task])[ix]
                loss[k] = ((prob - actual) ** 2).sum(1)
                tie = (prob == prob.max(1, keepdims=True)) & live[ix]
                hit[k] = (tie * actual).sum(1) / tie.sum(1)
            for k, dist in [("nearest", t["near"]), ("route", t["path"])]:
                gap = np.where(live[ix], matrix(t, dist)[ix], np.inf)
                tie = gap == gap.min(1, keepdims=True)
                hit[k] = (tie * actual).sum(1) / tie.sum(1)
            for kind, values, tests in [
                ("brier", loss, comparisons),
                (
                    "pick",
                    hit,
                    [
                        ("joint", "nearest"),
                        ("joint", "route"),
                        ("joint", "base"),
                        ("joint", "cue"),
                        ("forward", "joint"),
                        ("log_cone", "log_base"),
                        ("log_cone", "nearest"),
                    ],
                ),
            ]:
                for model, ref in tests:
                    if model not in values or ref not in values:
                        continue
                    if task not in ["help", "fast", "respond"] and ref not in ["base", "cue", "nearest"]:
                        continue
                    if scope != "all" and ref not in ["base", "cue", "nearest", "lag", "peer", "plain"]:
                        continue
                    a, b = values[model], values[ref]
                    rows.append(
                        dict(
                            test=kind,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(ix),
                            events=actual.any(1).sum(),
                            actors=actual.sum(),
                            value=a.mean(),
                            base=b.mean(),
                            **ci(b - a if kind == "brier" else a - b),
                        )
                    )
    return rows


def predict(d, t, x, forms, y):
    r = t["r"][t["e"]]
    val = fit(d, r, x, np.column_stack(list(y.values())), forms)
    return {name: dict(zip(y, v.T, strict=True)) for name, v in val.items()}


def compete(d, t, x, forms, y, p, rows):
    from cedarviewlink16 import conditional

    e = t["e"]
    r = t["r"]
    valid = t["live"][:, :, None]
    candidates = x[:, forms["compact"]]
    local = candidates[t["slot"]]
    summary = np.where(valid, local, -np.inf).max(1)
    group = np.c_[summary, (local * valid).sum(1) / valid.sum(1)]
    main = np.c_[x, group[e, 1:]]
    ids = np.r_[forms["cone"], np.arange(x.shape[1], main.shape[1])]
    options = {"full": ids}
    keys = ["help", "fast", "alive", "kill", "escort"]
    label = np.column_stack([y[k] for k in keys])
    direct = fit(d, r[e], main, label, options)["full"]
    for horizon in (32, 64, 192):
        pickup = (t["wait"] > 0) & (t["wait"] <= horizon)
        prob = fit(d, r, group, pickup[:, None], {"full": np.arange(group.shape[1])})["full"][e]
        a, b = [conditional(d, r[e], main, options, label, m[e], ["full"])["full"] for m in (pickup, ~pickup)]
        mixture = prob * a + (1 - prob) * b
        ci = bootstrap(d, r)
        for j, name in enumerate(keys):
            actual = matrix(t, y[name])
            trial = matrix(t, mixture[:, j])
            for ref, baseline in [("full", direct[:, j]), ("cone", p["cone"][name])]:
                control = matrix(t, baseline)
                loss = ((trial - actual) ** 2).sum(1)
                base = ((control - actual) ** 2).sum(1)
                rows.append(
                    dict(
                        test="compete",
                        task=name,
                        model="mix",
                        ref=ref,
                        cut=horizon,
                        n=len(r),
                        events=actual.any(1).sum(),
                        actors=pickup.sum(),
                        value=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                )
        p["mix" + str(horizon)] = dict(zip(keys, mixture.T, strict=True))


def run():
    d, t = load()
    y = events(t)
    x, forms = inputs(d, t)
    p = predict(d, t, x, forms, y)
    extra(d, t, x, forms, y, p)
    rows = score(d, t, y, p)
    compete(d, t, x, forms, y, p, rows)
    alerts(d, t, y, p, rows)
    sensitivity(d, t, y, p, rows)
    compare(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "asterview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

"""Can a quiet helper reach contact after a teammate takes a hit?

Development only. At a fresh preplant firearm injury to j surviving
the impact, take living helpers i with no gunfire for the latest 32
ticks through the pause and no estimated sightings at -16, -8, 0.
Use every eligible player, including those who die immediately or
never encounter a rival. Require team telemetry and public rosters.
No rival position, actual attacker identity or future pose in inputs.
Estimated sight uses nominal field of view, scope, map walls, smoke
and flash checks. Wakeview uses anonymous player_sound step messages
and firearm reports in unmatched friendly bins, 1100 and 2000 units
respectively. No evidence of hearing, communication or intent.

Opened means first sampled sight of any rival at +8..64 ticks at
8-tick intervals. First_open requires reveal by first shot or injury.
Late_open and Later add reveal after +16 and +32. Other outcomes use
+1..128 or round end. Delays are relative to impact, absent 999.
Contact means exchanging any firearm HP, Warning adds exchange after
32 ticks and first shot after 16. Long uses 64 and 32. Answer times
damage to the original attacker, used as label only. Help requires
answer before taking gun damage. Cover adds before teammate death.
Trade requires attacker killing j then i killing attacker with firearms.
Act requires firing before incoming or death. Safe requires dealing
damage without gun injury or death. Win is the helper's team result.

Base is friendly state, motion and static rays. Marker extends j's
current gaze 600 units. Fan probes near j's aim stop short of walls.
Projected access extrapolates the helper's last eight ticks by 16 or
32 ticks, ignoring collisions. Reverse negates displacement, Lag uses
prior movement and Peer a cyclic alternative with self fallback.
Team adds friendly cue summaries. Pulse adds own latest bin, Prior
uses previous bin and Other substitutes the peer. P also uses earlier
bins. Pool holds all listeners' cue totals fixed before adding Own or
Wrong histories. Tree and Muted are fixed boosted models with and
without personal anonymous cues. Other fits are ridge. All fits hold
out both teams, event and map. Positive gain favors model over ref.

Alerts take first qualifying pause per round then highest score.
A hits, B average forecast. Half and Second count successes beyond
32 and 64 ticks. Quiet adds firing only after 16. Lead median seconds
on hits. Assign compares selected helpers within contested injuries,
ties fractional. Within compares one pair of helpers at the same
injury with and without a cue or projected opening, matched by state,
gap and motion. Turn is gaining eight degrees toward the fixed marker
after 16 ticks. Shift subtracts earlier turn. Residual subtracts muted
forecast. Series intervals hold matches and predictions fixed.
Exploratory retrospective contrasts do not establish causality.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import first
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, unit


def load():
    d = development()[0]
    z = read()
    with np.load(OUT / "yarnview-local.npz") as f:
        row = np.flatnonzero((f["age"] == 0) & ~f["seen"] & ~f["prev_seen"] & ~f["older_seen"])
        t = {
            key: f[key][row]
            for key in (
                "e",
                "r",
                "tick",
                "clock",
                "age",
                "i",
                "j",
                "ally_live",
                "health",
                "ready",
                "flash",
                "gap",
                "ally_hp",
                "ally_shots",
                "peer_shots",
                "steps",
                "loud",
                "ally_seen",
                "loud32",
                "step32",
                "stopped",
                "nearest",
            )
        }
        t["row"] = row
        for name, key in dict(
            incoming="lag",
            outgoing="outgoing",
            fire="fire",
            exit="death",
            answer="answer",
            loss="ally_dead",
            retaliate="assist_kill",
        ).items():
            delay = f[key][row]
            assert (delay > 0).all()
            t[name] = np.where(delay <= 128, delay, 999)
    e, i, j = t["e"], t["i"], t["j"]
    assert t["ally_live"].all()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        ep = f["ep"]
        idx = np.searchsorted(ep, e)
        np.testing.assert_array_equal(ep[idx], e)
        signal = f["sound"][idx, :, :, :4]
        shot = f["shots"][idx, :, :4]
    with np.load(OUT / "yarnview-screen-local.npz") as f:
        np.testing.assert_array_equal(ep, f["ep"])
        on = f["on"]
        np.testing.assert_array_equal(f["ages"], np.arange(-8, 65, 8))
    shown = on[1, idx]
    assert not on[:2, idx, i].any()
    np.testing.assert_array_equal(shown[np.arange(len(e)), j], t["ally_seen"])
    # Post-cutoff sightings are outcomes; never serve as risk filters.
    future = on[2:, idx, i]
    t["reveal"] = np.where(future, np.arange(8, 65, 8)[:, None], 999).min(0)
    obs = signal[np.arange(len(e)), i]
    np.testing.assert_array_equal(obs[:, 0, 3], t["steps"])
    np.testing.assert_array_equal(obs[:, 1, 3], t["loud"])
    np.testing.assert_array_equal(obs[:, 0].sum(1), t["step32"])
    assert not shot[np.arange(len(e)), i].any()
    p = z["x"][e[:, None], z["off"].searchsorted([-16, -8, 0])]
    now = p[:, 2]
    friends = (np.arange(10) // 5 == i[:, None] // 5) & (now[:, :, 5] > 0)
    peers = friends & (np.arange(10) != i[:, None]) & (np.arange(10) != j[:, None])
    turn = (np.arange(10) - i[:, None] - 1) % 10
    alt = np.where(peers.any(1), np.where(peers, turn, 11).argmin(1), i)
    t.update(peer=alt, multi=alt != i, allies=friends.sum(1), foes=(now[:, :, 5] > 0).sum(1) - friends.sum(1))
    return d, z, t, p, signal, shot, shown, peers


def probe(d, t, p):
    n = len(p)
    a = np.arange(n)
    i, j = t["i"], t["j"]
    start = eye(p[a, 2, i])
    prior = eye(p[a, 1, i])
    old = eye(p[a, 0, i])
    ally = eye(p[a, 2, j])
    head = gaze(p[a, 2, j])
    t["marker"] = ally + 600 * head
    path = OUT / "spruceview-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            for key in ("e", "i", "marker"):
                np.testing.assert_array_equal(f[key], t[key])
            return f["field"], f["sight"], f["gap"], f["track"]
    delta = start - prior
    lag = prior - old
    peer = t["peer"]
    wrong = eye(p[a, 2, peer]) - eye(p[a, 1, peer])
    paths = np.stack(
        [
            start,
            start + 2 * delta,
            start + 4 * delta,
            start - 2 * delta,
            start - 4 * delta,
            start + 2 * lag,
            start + 4 * lag,
            start + 2 * wrong,
            start + 4 * wrong,
        ],
        axis=1,
    )
    theta = np.deg2rad(np.array([-30, -10, 0, 10, 30, 180]))[None, :]
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = head[:, 0, None], head[:, 1, None], head[:, 2, None]
    directions = np.stack([x * c - y * s, y * c + x * s, z + np.zeros_like(c)], axis=2)
    # Each proxy stays on the friendly ray, ending just short of
    # the first static obstruction. No hidden contact positions.
    field = np.zeros((n, len(paths[0]), 6, 3), bool)
    sight = np.zeros((n, len(paths[0])), bool)
    gap = np.zeros((n, 6))
    track = np.zeros((n, len(paths[0])), bool)
    for arena, k in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        loc = np.repeat(ally[k], 6, axis=0)
        offset = directions[k].reshape(-1, 3)
        distance = scene.run(
            np.ascontiguousarray(loc, dtype=np.float32),
            np.ascontiguousarray(offset, dtype=np.float32),
            query="DISTANCE",
        )
        gap[k] = distance.reshape(len(k), 6).clip(min=0, max=1800)
        origins = paths[k].reshape(-1, 3)
        sight[k] = clear(scene, origins, np.repeat(t["marker"][k], 9, axis=0)).reshape(len(k), 9)
        track[k] = clear(scene, origins, np.repeat(ally[k], 9, axis=0)).reshape(len(k), 9)
        for b, radius in enumerate((300, 750, 1500)):
            target = loc + offset * np.minimum(radius, (distance - 15).clip(min=1))[:, None]
            repeated = np.repeat(target.reshape(len(k), 1, 6, 3), 9, axis=1)
            rays = np.repeat(origins, 6, axis=0)
            field[k, :, :, b] = clear(scene, rays, repeated.reshape(-1, 3)).reshape(len(k), 9, 6)
        del mesh, scene, tri
    np.savez_compressed(path, e=t["e"], i=t["i"], marker=t["marker"], field=field, sight=sight, gap=gap, track=track)
    return field, sight, gap, track


def labels(d, z, t):
    from cedarview16 import events

    _, fall, killer, gun = events(d, z)
    r, i, j = t["r"], t["i"], t["j"]
    exit0 = fall[r, i] - t["clock"]
    np.testing.assert_array_equal(np.where(exit0 <= 128, exit0, 999), t["exit"])
    enemy = z["i"][t["e"]]
    assert (enemy // 5 != i // 5).all()
    traded = (
        (t["retaliate"] > t["loss"]) & (t["retaliate"] <= 128) & (killer[r, j] == enemy) & gun[r, j] & gun[r, enemy]
    )
    reveal, fire, shot, hit, loss, answer = (t[k] for k in ("reveal", "fire", "outgoing", "incoming", "loss", "answer"))
    exchange = np.minimum(hit, shot)
    t["exchange"] = exchange
    opened = reveal <= 64
    hit_first = (hit < shot) & (hit <= 128)
    visible = opened & (reveal <= fire) & (reveal <= hit)
    gate = visible & (reveal > 16)
    help0 = (answer <= 128) & (answer < hit)
    return dict(
        opened=opened,
        late_open=gate,
        first_open=visible,
        later=visible & (reveal > 32),
        exposed=opened & (hit <= 128) & (reveal <= hit),
        contact=exchange <= 128,
        warning=(exchange > 32) & (exchange <= 128) & (fire > 16),
        long=(exchange > 64) & (exchange <= 128) & (fire > 32),
        hit=hit <= 128,
        deal=shot <= 128,
        help=help0,
        cover=help0 & (answer < loss),
        trade=traded,
        safe=(shot <= 128) & (hit > 128) & (t["exit"] > 128),
        win=d.win.to_numpy()[r] == (i < 5),
        caught=(hit < fire),
        first=hit_first,
        act=(fire < hit) & (fire < t["exit"]),
        entry=visible & (exchange <= 128),
        late_entry=gate & (exchange <= 128),
        dead=t["exit"] <= 128,
    )


def design(d, z, t, p, signal, shot, shown, peers):
    field, sight, depth, track = probe(d, t, p)
    i, j = t["i"], t["j"]
    a = np.arange(len(i))
    now = p[a, 2, i]
    ally = p[a, 2, j]
    before = p[a, 1, i]
    old = p[a, 0, i]
    eye0 = eye(now)
    rel = eye(ally) - eye0
    delta = eye0 - eye(before)
    speed = np.linalg.norm(delta[:, :2], axis=1) * 8
    approach = (unit(rel) * delta).sum(1)
    marker = t["marker"] - eye0
    theta = angle(gaze(now), marker)
    theta_prev = angle(gaze(before), marker)
    gap = t["gap"]
    t.update(
        velocity=speed,
        turn=angle(gaze(now), gaze(before)),
        approach=approach,
        line=sight[:, 0],
        projected=sight[:, 2],
        line_ally=track[:, 0],
        aim=theta,
        aim_gain=theta_prev - theta,
        fan=field[:, 0, :5].mean((1, 2)),
        future_fan=field[:, 2, :5].mean((1, 2)),
        depth=depth[:, 2],
    )
    pose = np.c_[
        np.ones(len(i)),
        i < 5,
        (t["clock"] - z["start"][t["e"]]) / 6400,
        t["allies"],
        t["foes"],
        now[:, 5:8] / [100, 100, 5000],
        now[:, 8].clip(max=30) / 30,
        now[:, 9:12],
        t["flash"],
        t["ready"],
        ally[:, 5:8] / [100, 100, 5000],
        ally[:, 9:12],
        ally[:, 14] > 0,
        gap / 1200,
        np.exp(-gap / 500),
        np.exp(-gap / 150),
        gap < 350,
        gap < 700,
        t["nearest"],
        t["ally_shots"],
        t["peer_shots"],
        (peers & shown).sum(1),
        t["ally_seen"],
        t["multi"],
    ]
    kin = np.c_[
        speed / 240,
        t["stopped"],
        t["turn"] / 60,
        approach / 32,
        angle(gaze(now), rel) / 90,
        np.linalg.norm(eye(before) - eye(old), axis=1) / 32,
        angle(gaze(before), gaze(old)) / 60,
        np.linalg.norm(eye(ally) - eye(p[a, 1, j]), axis=1) / 32,
        angle(gaze(ally), gaze(p[a, 1, j])) / 60,
        np.linalg.norm(marker, axis=1) / 1200,
        theta / 90,
        np.exp(-theta / 10),
        (theta_prev - theta) / 45,
        angle(gaze(now), gaze(ally)) / 90,
        ((p[:, 2, :, 5] > 0) & peers & (np.linalg.norm(p[:, 2, :, :3] - now[:, None, :3], axis=2) < 500)).sum(1),
    ]
    static = np.c_[
        t["line"],
        t["line_ally"],
        depth[:, 2] / 1800,
        depth[:, :5].mean(1) / 1800,
        field[:, 0, 2],
        field[:, 0, :5].mean(1),
        t["fan"],
        t["fan"] * np.exp(-theta / 15),
    ]

    def predict(idx):
        near = field[:, idx, :5]
        far = field[:, idx + 1, :5]
        follow = eye0 + delta * 4
        if idx == 3:
            follow = eye0 - delta * 4
        if idx == 5:
            follow = eye0 + (eye(before) - eye(old)) * 4
        if idx == 7:
            follow = eye0 + (eye(p[a, 2, t["peer"]]) - eye(p[a, 1, t["peer"]])) * 4
        angle0 = angle(gaze(now), t["marker"] - follow)
        short = near.mean((1, 2))
        full = far.mean((1, 2))
        return np.c_[
            near.mean(1),
            far.mean(1),
            sight[:, idx : idx + 2],
            track[:, idx : idx + 2],
            (far & ~field[:, 0, :5]).mean((1, 2)),
            (near & ~field[:, 0, :5]).mean((1, 2)),
            full * np.exp(-angle0 / 15),
            short * t["ally_seen"],
            full * t["ally_seen"],
            np.exp(-angle0 / 20),
        ]

    self0 = signal[a, i]
    other = signal[a, t["peer"]]
    totals = np.c_[
        (peers[:, :, None, None] * signal).sum((1, 3)) / 4,
        signal[a, j].sum(2),
        (peers * shot.sum(2)).sum(1),
        shot[a, j].sum(1),
    ]

    def sound(obs):
        return np.c_[
            obs, obs * t["ally_seen"][:, None], obs * t["future_fan"][:, None], obs * np.exp(-gap[:, None] / 500)
        ]

    actual = sound(self0[:, :, 3])
    prior = sound(self0[:, :, 2])
    swap = sound(other[:, :, 3])
    history = np.c_[self0[:, :, :3].sum(2), self0[:, :, 1], self0[:, :, 2]]
    matrices = [pose]
    forms = {"state": np.arange(pose.shape[1])}

    def add(name, parent, u):
        start = sum(x.shape[1] for x in matrices)
        forms[name] = np.r_[forms[parent], start : start + u.shape[1]]
        matrices.append(u)

    add("motion", "state", kin)
    add("base", "motion", static)
    for key, idx in (("forward", 1), ("reverse", 3), ("lag", 5), ("peer", 7)):
        add(key, "base", predict(idx))
    add("team", "forward", totals)
    add("pulse", "team", actual)
    add("prior", "team", prior)
    add("other", "team", swap)
    add("short", "team", sound(self0[:, 0:1, 3]))
    add("loud", "team", sound(self0[:, 1:2, 3]))
    add("history", "team", history)
    add("p", "history", actual)
    # All living listeners contribute to the same team total, even the
    # candidate. The named slot is the only change from team to own.
    helper = peers.copy()
    helper[a, i] = True
    group = (helper[:, :, None, None] * signal).sum(1).reshape(len(a), 8)
    add("pool", "forward", np.c_[group, signal[a, j].reshape(len(a), 8)])
    add("own", "pool", self0.reshape(len(a), 8))
    add("wrong", "pool", other.reshape(len(a), 8))
    matrix = np.column_stack(matrices)
    assert np.isfinite(matrix).all()
    return matrix, forms


def nonlinear(d, t, y):
    from exactbridge16 import partners
    from sklearn.ensemble import HistGradientBoostingClassifier

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    values = np.column_stack(
        [
            t[key]
            for key in (
                "gap",
                "nearest",
                "ready",
                "health",
                "ally_hp",
                "allies",
                "foes",
                "flash",
                "ally_seen",
                "ally_shots",
                "peer_shots",
                "velocity",
                "turn",
                "stopped",
                "approach",
                "aim",
                "aim_gain",
                "line",
                "line_ally",
                "depth",
                "fan",
                "projected",
                "future_fan",
            )
        ]
    )
    fields = np.c_[values, t["future_fan"] - t["fan"], t["i"] < 5]
    actual = np.c_[fields, t["steps"], t["loud"], t["step32"], t["loud32"]]
    final = {}
    for name, x in (("tree", actual), ("muted", fields)):
        values = {}
        for label in ("contact", "warning"):
            pred = np.zeros(len(r))
            for tr, te in splits:
                model = HistGradientBoostingClassifier(
                    max_iter=38,
                    max_leaf_nodes=7,
                    max_bins=32,
                    l2_regularization=5,
                    min_samples_leaf=80,
                    early_stopping=False,
                    random_state=16,
                )
                model.fit(x[tr[code]], y[label][tr[code]])
                pred[te[code]] = model.predict_proba(x[te[code]])[:, 1]
            values[label] = pred
            print(name, label, ((pred - y[label]) ** 2).mean(), flush=True)
        final[name] = values
    return final


def solve():
    d, z, t, p, signal, shot, shown, peers = load()
    x, forms = design(d, z, t, p, signal, shot, shown, peers)
    y = labels(d, z, t)
    t.update(y)
    raw = fit(d, t["r"], x, np.column_stack(list(y.values())), forms)
    pred = {key: dict(zip(y, vals.T, strict=True)) for key, vals in raw.items()}
    pred.update(nonlinear(d, t, y))
    for model in ("base", "p", "forward", "team", "history", "tree", "muted"):
        t.update({model + "_" + label: est for label, est in pred[model].items()})
    np.savez_compressed(OUT / "spruceview-local.npz", **t)
    return d, t, y, pred


def score(d, t, y, p, rows):
    r = t["r"]
    pairs = [
        ("motion", "state"),
        ("base", "motion"),
        ("forward", "base"),
        ("forward", "reverse"),
        ("forward", "lag"),
        ("forward", "peer"),
        ("team", "forward"),
        ("own", "pool"),
        ("own", "wrong"),
        ("pulse", "team"),
        ("pulse", "prior"),
        ("pulse", "other"),
        ("pulse", "loud"),
        ("pulse", "short"),
        ("p", "history"),
        ("p", "team"),
        ("p", "base"),
        ("p", "state"),
    ]
    for scope, mask in dict(
        all=r >= 0,
        near=t["gap"] < 600,
        shared=t["multi"],
        blind=~t["line_ally"],
        cue=t["steps"] | t["loud"],
        ally=t["ally_seen"],
        cool=~t["flash"] & t["ready"],
    ).items():
        k = np.flatnonzero(mask)
        boot = bootstrap(d, r[k])
        for name, ref in (
            pairs if scope == "all" else [("p", "base"), ("p", "team"), ("forward", "base"), ("pulse", "other")]
        ):
            for label in y if scope == "all" else ("opened", "late_open", "contact", "warning", "help", "win"):
                value = y[label][k]
                a = (value - p[name][label][k]) ** 2
                b = (value - p[ref][label][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model=name,
                        ref=ref,
                        label=label,
                        n=len(k),
                        rate=value.mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def alerts(d, t, y, p, rows):
    r = t["r"]
    for label, delay, limits in [
        ("opened", "reveal", [0.2, 0.3, 0.4]),
        ("first_open", "reveal", [0.2, 0.3]),
        ("late_open", "reveal", [0.15, 0.25]),
        ("contact", "exchange", [0.3, 0.45]),
        ("warning", "exchange", [0.2, 0.3]),
        ("long", "exchange", [0.1]),
        ("hit", "incoming", [0.2]),
        ("help", "answer", [0.15, 0.25]),
        ("safe", "outgoing", [0.15]),
        ("act", "fire", [0.4, 0.55]),
    ]:
        for model in ("p", "base", "team", "tree", "muted"):
            if label not in p[model]:
                continue
            estimate = p[model][label]
            for cut in limits:
                ix = np.flatnonzero(estimate >= cut)
                if len(ix) < 12:
                    continue
                k = ix[first(r[ix], t["clock"][ix], estimate[ix])]
                v = y[label][k]
                dt = t[delay][k][v]
                rows.append(
                    dict(
                        test="alert",
                        scope=str(cut),
                        label=label,
                        model=model,
                        n=len(k),
                        rate=v.mean(),
                        a=v.sum(),
                        b=estimate[k].mean(),
                        lead=np.median(dt) / 64 if len(dt) else np.nan,
                        half=(dt > 32).sum(),
                        second=(dt > 64).sum(),
                        quiet=(v & (t["fire"][k] > 16)).sum(),
                        **bootstrap(d, r[k])(v - estimate[k]),
                    )
                )


def assignment(d, t, p, rows):
    # Give each contested injury one vote. Ties share the vote.
    e = t["e"]
    group, first_idx, g, n = np.unique(e, return_index=True, return_inverse=True, return_counts=True)
    r = t["r"][first_idx]
    for label in ("contact", "warning", "help", "opened", "trade"):
        candidates = {
            "near": -t["gap"],
            "base": p["base"][label],
            "p": p["p"][label],
            "own": p["own"][label],
            "wrong": p["wrong"][label],
        }
        if label in p["tree"]:
            candidates.update(tree=p["tree"][label], muted=p["muted"][label])
        masks = {"all": n > 1}
        once = np.zeros(len(r), bool)
        ok = np.flatnonzero(n > 1)
        once[ok[first(r[ok], t["clock"][first_idx[ok]], np.zeros(len(ok)))]] = True
        masks["round"] = once
        result = {}
        for method, pred in candidates.items():
            high = np.full(len(group), -np.inf)
            np.maximum.at(high, g, pred)
            selected = pred == high[g]
            result[method] = np.bincount(g, selected & t[label]) / np.bincount(g, selected)
        for scope, use in masks.items():
            boot = bootstrap(d, r[use])
            for name, ref in [("p", "base"), ("p", "near"), ("own", "wrong"), ("tree", "muted"), ("tree", "near")]:
                if name not in result:
                    continue
                a = result[name][use]
                b = result[ref][use]
                rows.append(
                    dict(
                        test="assign",
                        scope=scope,
                        label=label,
                        model=name,
                        ref=ref,
                        n=len(a),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(a - b),
                    )
                )


def actions(d, t, rows):
    # Later movement and orientation are used strictly as outcomes.
    z = read()
    e, i = t["e"], t["i"]
    anchor = t["marker"]

    def frame(dt):
        return z["x"][e, z["off"].searchsorted(dt), i]

    old = frame(-16)
    current = frame(0)
    later = frame(16)
    end = frame(32)
    point = anchor - eye(current)

    def toward(frame):
        return angle(gaze(frame), point)

    def advance(frame):
        return ((eye(frame) - eye(current)) * unit(point)).sum(1)

    live16 = (z["remaining"][e] > 16) & (t["exit"] > 16) & (later[:, 5] > 0)
    live32 = (z["remaining"][e] > 32) & (t["exit"] > 32) & (end[:, 5] > 0)
    pre = toward(old) - toward(current)
    after = toward(current) - toward(later)
    signed = toward(current) - toward(end)
    before = pre >= 8
    turn = (after >= 8) & live16
    outcomes = dict(
        before=before,
        turn=turn,
        turn32=(signed >= 12) & live32,
        new_turn=turn & ~before,
        shift=turn.astype(float) - before,
        approach=(advance(end) > 30) & live32,
        retreat=(advance(end) < -30) & live32,
        previous=(-advance(old) > 15),
        shot=t["fire"] <= 32,
        opened=t["opened"],
        contact=t["contact"],
        warning=t["warning"],
        help=t["help"],
        trade=t["trade"],
        dead=t["dead"],
        gap=t["gap"],
        speed=t["velocity"],
        fan=t["future_fan"],
        yaw=t["aim"],
        residual=t["contact"] - t["muted_contact"],
    )
    group, start, g = np.unique(e, return_index=True, return_inverse=True)
    r = t["r"][start]
    for name, flag in dict(
        step=t["steps"], gun=t["loud"], recent=t["step32"] > 0, opening=t["projected"] & ~t["line"]
    ).items():
        left = []
        for side in (flag, ~flag):
            ix = np.flatnonzero(side)
            order = np.lexsort((i[ix], g[ix]))
            left.append(ix[order])
        x, y0 = left
        if not len(x):
            continue
        # Enumerate only discordant helpers in the same injury.
        l, h = np.searchsorted(g[y0], [g[x], g[x] + 1])
        count = h - l
        a = np.repeat(x, count)
        b = y0[np.repeat(l - count.cumsum() + count, count) + np.arange(len(a))]
        assert (e[a] == e[b]).all()
        dist = np.abs(t["gap"][a] - t["gap"][b])
        speed = np.abs(t["velocity"][a] - t["velocity"][b])
        yaw = np.abs(t["aim"][a] - t["aim"][b])
        cost = (
            dist / 300
            + speed / 150
            + yaw / 60
            + np.abs(t["fan"][a] - t["fan"][b])
            + 0.5 * (t["ready"][a] != t["ready"][b])
        )
        for key, mask in dict(
            context=dist <= 450, close=(dist <= 250) & (speed <= 120) & (yaw <= 75) & (t["ready"][a] == t["ready"][b])
        ).items():
            q = np.flatnonzero(mask)
            if not len(q):
                continue
            order = q[np.argsort(cost[q], kind="stable")]
            _, j = np.unique(e[a[order]], return_index=True)
            take = order[j]
            if len(take) < 15:
                continue
            boot = bootstrap(d, r[g[a[take]]])
            for label, value in outcomes.items():
                obs = value[a[take]].astype(float)
                control = value[b[take]].astype(float)
                rows.append(
                    dict(
                        test="within",
                        scope=key,
                        model=name,
                        label=label,
                        n=len(take),
                        a=obs.mean(),
                        b=control.mean(),
                        **boot(obs - control),
                    )
                )


def main():
    d, t, y, p = solve()
    rows = []
    for label in ("contact", "warning"):
        for ref in ("p", "muted"):
            a = (y[label] - p["tree"][label]) ** 2
            b = (y[label] - p[ref][label]) ** 2
            rows.append(
                dict(
                    test="score",
                    scope="all",
                    model="tree",
                    ref=ref,
                    label=label,
                    n=len(a),
                    rate=y[label].mean(),
                    a=a.mean(),
                    b=b.mean(),
                    **bootstrap(d, t["r"])(b - a),
                )
            )
    assignment(d, t, p, rows)
    actions(d, t, rows)
    score(d, t, y, p, rows)
    alerts(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "spruceview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()

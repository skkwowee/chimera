"""Can the killer or an ally cover a second contact? Development only.

All 7896 Rowan pauses 1..8 ticks after opposing firearm death following
fresh preplant injury by <=55 ticks. No selection on later survival,
sight or response. All horizons end after 128 ticks or at round end.
Select the potentially visible rival closest to the player's crosshair
by head or torso angle. Tracks require potential views at both times.
No hidden rival position or identity enters a predictor. Assume friendly
telemetry and estimated sightings with nominal FOV, smoke, scope, flash,
and map checks, not actual communication or perception. Personal step
and gun bins use Rowan's anonymous proxies. The rival facing variant
uses coarse yaw of a currently visible contact as a body-facing proxy;
not pixel information. The main P forecasts omit this proxy. Frontal
means within 30 horizontal degrees, Toward within 60, Away beyond 120.
Side means nonfrontal. Old freezes yaw eight ticks earlier when tracked,
otherwise retains current. Binned quantizes world yaw to 90 degrees.
Broad uses only Toward. Body orientation diagnostics remain separate.

Same_hit means this second rival damages the player by firearm. Own_hit
and Ally_hit denote the player or a teammate hurting this rival; Saved
means ally beats that rival's first hit and player's death, without
claiming causation. Safe is any outgoing gun damage with no gun injury
or death. Back is firearm death to a living opponent. Delays relative
to Rowan pause, 999 absent. Late is a first gun injury after 32 ticks.
Strike means the player damages that rival within 64 ticks, before
any incoming gun damage and before ally damage to that rival. Window
requires Strike at ticks 17..64, with faster outcomes scored as misses.
Danger means that rival hits the player within 32 ticks. Give reverses
roles. Alone means the rival hits before own or ally damage. Pressure
requires that rival among first incoming sources, Exposed_late after
32 ticks. No survival filter. Break is surviving with a
blocked static torso ray to this frozen point by the next sample near
+16 or +32. Earlier missing grid times round down eight ticks.

Team and map and event exclusions use the same development ridge folds
as Rowan. Base drops pre-death injury age. Motion projects the player's
movement 16/32 ticks vs opposite or stale displacement. Shared compares
teammate potential sight and aim with assignment controls. Facing
uses only coarse visible orientation. Brier gains favor model over ref.
Exploratory pointwise series intervals hold forecasts fixed. Alerts take
first qualifying call per round then highest forecast. A counts successes,
B mean probability, gain observed minus expected. Half and Second count
success after 32 and 64 ticks. Lead median seconds on successes.
Outcomes requiring a sighted rival use only current sightings in
training and assign zero otherwise. Compact fits a 12-column regularized
logistic model (Simple) or adds Frontal and Toward (Simple_body).
Rules use first qualifying episode per round, tie by angle. Named uses
the aligned ally with best estimated crosshair, with Shared including
cases outside 10 degrees. A counts hits; intervals are raw frequencies.

Sound compares latest eight ticks against previous bin and nearest
friendly, suppressing anonymous estimates in bins with in-range allies.
Source attribution is retrospective only; emitters may overlap. Greedy
matching pairs distinct rounds without replacement on state, geometry,
motion and cues, range gap <400. Require same Frontal status except
when comparing orientation. Residuals subtract held Team, or P for
the Side contrast. No inference about effects of changing behavior.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from arborview16 import contrast
from bayview16 import fit
from cedarview16 import closest, first
from history16 import OUT
from rotateroute16 import bootstrap
from rowanview16 import base, design, labels, sounds
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import angle, eye, gaze, torso, unit


def lines(d, z, t, x, fall):
    # Project from current pose and keep later measured lines for
    # evaluation only. Include fatalities in the denominator.
    r, i, e = t["r"], t["i"], t["e"]
    a = np.arange(len(i))
    seen = t["seen"]
    old = eye(x[a, 0, i])
    past = eye(x[a, 1, i])
    origin = eye(x[a, 2, i])
    delta = origin - past
    source = [origin]
    for step in (delta, -delta, past - old):
        source.extend((origin + 2 * step, origin + 4 * step))
    alive = []
    for dt in [16, 32]:
        h = z["off"].searchsorted(t["age"] + dt, side="right") - 1
        stamp = z["off"][h]
        actor = z["x"][e, h, i]
        alive.append((z["remaining"][e] > stamp) & (fall[r, i] > t["tick"] + stamp) & (actor[:, 5] > 0))
        source.append(eye(actor))
    paths = np.stack(source, axis=1)
    path = OUT / "juniperview-lines-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["marker"], t["marker"])
            np.testing.assert_array_equal(f["e"], t["e"])
            open_line = f["lines"]
    else:
        open_line = np.zeros(paths.shape[:2], bool)
        for name, ix in d.iloc[r].groupby("map").indices.items():
            k = ix[seen[ix]]
            if len(k) == 0:
                continue
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            start = paths[k].reshape(-1, 3)
            end = np.repeat(t["marker"][k], paths.shape[1], axis=0)
            open_line[k] = clear(scene, start, end).reshape(len(k), -1)
            del mesh, scene, tri
        np.savez_compressed(path, e=e, marker=t["marker"], lines=open_line)
    broken = open_line[:, 0, None] & ~open_line
    t.update(
        line=open_line[:, 0], projected=broken[:, 1], projected32=broken[:, 2], reverse=broken[:, 3], stale=broken[:, 5]
    )
    for j, key in enumerate(("16", "32")):
        t["break" + key] = broken[:, 7 + j] & alive[j]
        t["live" + key] = alive[j]
    return broken[:, :7]


def outcomes(ev, t, chosen):
    r, i = t["r"], t["i"]
    log = ev[
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 6] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    ]
    start, end = np.searchsorted(log[:, 0], [r, r + 1])
    n = end - start
    a = np.repeat(np.arange(len(r)), n)
    table = log[np.repeat(start - n.cumsum() + n, n) + np.arange(len(a))]
    tick = table[:, 1] - t["clock"][a]
    actor, victim = table[:, 2], table[:, 3]
    foe = chosen[a]
    me = i[a]

    def lag(when):
        k = when & (tick > 0) & (tick <= 128)
        out = np.full(len(r), 999)
        np.minimum.at(out, a[k], tick[k])
        return out

    threat = lag((actor == foe) & (victim == me))
    response = lag((actor == me) & (victim == foe))
    assist = lag((actor // 5 == me // 5) & (actor != me) & (victim == foe))
    cover = lag((actor == t["coverer"][a]) & (victim == foe))
    t.update(threat=threat, response=response, assist=assist, cover=cover)
    assert np.all(threat >= t["incoming"]) and np.all(response >= t["outgoing"])
    return dict(
        same_hit=threat <= 128,
        window=(response > 16) & (response <= 64) & (response < t["incoming"]) & (response < assist),
        strike=(response <= 64) & (response < t["incoming"]) & (response < assist),
        danger=(threat <= 32),
        give=(response <= 32),
        denied=(threat <= 32) & (threat < response) & (threat < assist),
        own_hit=response <= 128,
        ally_hit=assist <= 128,
        saved=(assist < threat) & (assist < t["exit"]),
        alone=(threat < assist) & (threat < response),
        exposed_late=(threat == t["incoming"]) & (threat > 32) & (threat <= 128),
        outfirst=(response < threat),
        exchange=(response <= 128) & (threat <= 128),
        pressure=(threat == t["incoming"]) & (threat <= 128),
        safe=t["deal"] & ~t["hit"] & ~t["lost"],
        break16=t["break16"],
        break32=t["break32"],
    )


def ally_state(t, x, v, others, chosen, shots, heard):
    i = t["i"]
    n = len(i)
    a = np.arange(n)
    player = x[:, 2]
    crew = others
    marker = t["marker"]
    shared = crew & v[a, 2, :, chosen] & t["seen"][:, None]
    ally_views = crew & v[:, 2].any(2)
    loc = eye(player.reshape(n * 10, -1)).reshape(n, 10, 3)
    path = marker[:, None] - loc
    dist = np.linalg.norm(path, axis=2)
    orient = gaze(player.reshape(n * 10, -1))
    error = angle(orient, path.reshape(-1, 3)).reshape(n, 10)
    old = gaze(x[:, 1].reshape(n * 10, -1))
    prior_error = angle(old, path.reshape(-1, 3)).reshape(n, 10)
    origin = loc[a, i]
    parallax = angle(np.repeat(marker - origin, 10, axis=0), path.reshape(-1, 3)).reshape(n, 10)
    best = np.where(shared, error, 999).argmin(1)
    informed = shared.any(1)
    assigned = np.where(informed, best, -1)
    aligned = shared & (error <= 10)
    t.update(
        coverer=assigned,
        shared=informed,
        aligned=aligned.any(1),
        cover_angle=np.where(informed, error[a, best], 0),
        cover_range=np.where(informed, dist[a, best], 0),
    )
    gun = shots[:, :, 0] > 0
    alert = heard[:, :, :, 0].any(2)
    ready = (player[:, :, 8] > 0) & (player[:, :, 9] == 0) & (player[:, :, 14] <= 0)
    q = np.arange(10)
    offset = (q[None, None, :] - q[None, :, None] - 1) % 10
    peer = np.where(crew[:, None, :], offset, 11).argmin(2)

    def encode(mask, aim, shot, able, signal):
        close = mask & (aim <= 10)
        return np.c_[
            mask.any(1),
            mask.sum(1),
            close.any(1),
            (close & able).any(1),
            (mask & shot).any(1),
            (close & shot).any(1),
            (mask & signal).any(1),
            (mask * np.exp(-aim / 12)).max(1),
            (mask * np.exp(-dist / 850)).max(1),
            (mask & (parallax >= 20)).any(1),
        ]

    def wrong(m):
        return m[a[:, None], peer]

    info = np.c_[
        ally_views.sum(1),
        ((ally_views) & gun).sum(1),
        (ally_views & alert).sum(1),
        (crew & ready).sum(1),
        (crew & gun).sum(1),
        t["seen"] & ally_views.any(1),
    ]
    return dict(
        team=info,
        shared=encode(shared, error, gun, ready, alert),
        prior=encode(shared, prior_error, shots[:, :, 1] > 0, ready, heard[:, :, :, 1].any(2)),
        swap=encode(shared, wrong(error), wrong(gun), wrong(ready), wrong(alert)),
        general=encode(crew & t["seen"][:, None], error, gun, ready, alert),
    )


def contact(t, x, v):
    i = t["i"]
    a = np.arange(len(i))
    p = x[a, 2, i]
    prev = x[a, 1, i]
    chosen, c, _ = closest(x[:, 2], v[a, 2, i], i)
    visible = chosen >= 0
    np.testing.assert_array_equal(visible, t["seen"])
    mark = torso(c) * visible[:, None]
    point = mark - eye(p)
    distance = np.linalg.norm(point, axis=1) * visible
    direction = gaze(p)
    error = angle(direction, point) * visible
    tracked = visible & v[a, 1, i, chosen]
    earlier = visible & v[a, 0, i, chosen]
    incoming_change = angle(gaze(prev), point) - error
    delta = eye(p) - eye(prev)
    travel = (unit(point) * delta).sum(1)
    old = np.zeros_like(c)
    old[tracked] = x[a[tracked], 1, chosen[tracked]]
    lateral = angle(point, torso(old) - eye(p))
    target_gain = angle(direction, torso(old) - eye(p)) - error
    t.update(
        marker=mark,
        angle=error,
        range=distance,
        track=tracked,
        turn_toward=visible & (incoming_change > 5),
        approach=travel * visible,
    )
    features = np.c_[
        visible,
        visible & ~tracked,
        tracked & earlier,
        error / 60,
        distance / 1200,
        visible * incoming_change.clip(-30, 30) / 30,
        visible * travel / 32,
        tracked * lateral / 30,
        tracked * target_gain.clip(-30, 30) / 30,
        visible & t["turn_toward"],
        visible & t["shot_recent"],
        visible & t["loud"],
        visible & t["close"],
    ]
    return chosen, features


def body_orientation(t, x, chosen):
    # Sensitivity only. Coarse bins of the visible model's horizontal
    # facing proxy. Omitted from the main forecast.
    i = t["i"]
    a = np.flatnonzero(t["seen"])
    pose = x[a, 2, chosen[a]]
    bearing = x[a, 2, i[a], :2] - pose[:, :2]
    theta = np.degrees(np.arctan2(bearing[:, 1], bearing[:, 0]))
    yaw = (pose[:, 3] - theta + 180) % 360 - 180

    def coarse(offset):
        err = np.abs((yaw + offset + 180) % 360 - 180)
        out = np.zeros((len(i), 4), bool)
        out[a] = np.c_[err <= 30, err <= 60, err > 120, (err <= 30) & t["shot_recent"][a]]
        return out

    facing = coarse(0)
    previous = pose[:, 3].copy()
    track = t["track"][a]
    q = a[track]
    previous[track] = x[q, 1, chosen[q], 3]
    stale = coarse(previous - pose[:, 3])
    quantized = coarse(90 * np.rint(pose[:, 3] / 90) - pose[:, 3])
    broad = coarse(0)[:, [1]]
    t["frontal"] = facing[:, 0]
    t["toward"] = facing[:, 1]
    t["away"] = facing[:, 2]
    t["prior_frontal"] = stale[:, 0] & t["track"]
    return facing, coarse(90), stale, quantized, broad


def acoustic(d, t, ev, z, chosen, heard, mat, forms, personal, crew, path, facing, rows):
    # Keep friendly and personal motion, friendly firing, personal
    # sight, shared sight and geometry fixed. Only vary the anonymous
    # step and discharge indicators. Compare the same bin at nearest
    # ally and a personal earlier bin. Pool sound only, no source IDs.
    i = t["i"]
    k = np.flatnonzero(t["seen"])
    own = heard[k, i[k], :, 0]
    near = heard[k, t["nearest"][k], :, 0]
    prior = heard[k, i[k], :, 1]
    current = np.c_[own, t["close"][k]]
    stale = np.c_[prior, t["prior"][k]]
    swap = np.c_[near, t["peer"][k]]
    fixed = np.c_[
        mat[:, forms["wall"]],
        personal[:, :-2],
        crew["team"][:, [0, 1, 3, 4, 5]],
        crew["shared"][:, [0, 1, 2, 3, 4, 5, 7, 8, 9]],
        path[:, 1:3],
        t["line"],
    ][k]
    yy = ["danger", "window", "same_hit", "back", "ally_hit", "early", "win"]
    y = np.column_stack([t[label][k] for label in yy])
    boot = bootstrap(d, t["r"][k])
    for scope, f in [("player", fixed), ("body", np.c_[fixed, facing[k]])]:
        x = np.c_[f, current, stale, swap]
        n = f.shape[1]
        index = np.arange(n)
        design = dict(
            no_sound=index,
            actual=np.r_[index, n : n + 3],
            stale=np.r_[index, n + 3 : n + 6],
            peer=np.r_[index, n + 6 : n + 9],
            step=np.r_[index, n, n + 2],
            gun=np.r_[index, n + 1],
        )
        pred = fit(d, t["r"][k], x, y, design)
        for key, control in pred.items():
            if key == "actual":
                continue
            for j, label in enumerate(yy):
                a = (pred["actual"][:, j] - y[:, j]) ** 2
                b = (control[:, j] - y[:, j]) ** 2
                rows.append(
                    dict(
                        test="sound",
                        scope=scope,
                        label=label,
                        model="actual",
                        ref=key,
                        n=len(k),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )
    # Retrospective emitters only. These identities are not exported.
    log = ev[(ev[:, 2] >= 0) & ((ev[:, 5] == 3) | ((ev[:, 5] == 2) & (ev[:, 4] == 1)))]
    r = t["r"][k]
    start, end = np.searchsorted(log[:, 0], [r, r + 1])
    n = end - start
    w = np.repeat(np.arange(len(k)), n)
    record = log[np.repeat(start - n.cumsum() + n, n) + np.arange(len(w))]
    lag = t["clock"][k[w]] - record[:, 1]
    keep = (lag >= 0) & (lag < 8) & (record[:, 2] != i[k[w]])
    w, lag, src, shot = w[keep], lag[keep], record[keep, 2], record[keep, 5] == 2
    a = k[w]
    dt = t["age"][a] - lag
    hi = z["off"].searchsorted(dt)
    assert (z["off"][hi] <= t["age"][a]).all()
    lo = hi - 1
    ratio = ((dt - z["off"][lo]) / (z["off"][hi] - z["off"][lo]))[:, None]

    def point(who):
        return (1 - ratio) * z["x"][t["e"][a], lo, who, :3] + ratio * z["x"][t["e"][a], hi, who, :3]

    dist = np.linalg.norm(point(i[a]) - point(src), axis=1)

    def flag(ok):
        return np.bincount(w[ok], minlength=len(k)) > 0

    for scope, match in [
        ("close", ~shot & (dist <= 700)),
        ("steps", ~shot & (dist <= 1100)),
        ("loud", shot & (dist <= 2000)),
    ]:
        rival = flag(match & (src == chosen[a]))
        victim = flag(match & (src == t["j"][a]))
        friend = flag(match & (src // 5 == i[a] // 5))
        use = t[scope][k]
        np.testing.assert_array_equal(use, flag(match) & ~friend)
        for label, mask in dict(
            rival=rival, fallen=victim, fallen_not_rival=victim & ~rival, neither=~rival & ~victim
        ).items():
            rows.append(
                dict(test="source", scope=scope, label=label, n=use.sum(), a=mask[use].sum(), rate=mask[use].mean())
            )


def compact(d, t, p, rows):
    # With only 594 eligible cases, compare the rich ridge against
    # a small regularized model. Shrink strongly; avoid tuning on alerts.
    from exactbridge16 import partners
    from scipy.special import expit

    k = np.flatnonzero(t["seen"])
    r = t["r"][k]
    boot = bootstrap(d, r)
    x = np.c_[
        np.ones(len(k)),
        np.exp(-t["angle"][k] / 10),
        t["range"][k] / 1200,
        t["track"][k],
        t["shared"][k],
        t["projected"][k],
        t["ready"][k],
        t["hp"][k] / 100,
        t["speed"][k] / 200,
        t["shot_recent"][k],
        t["loud"][k],
        t["close"][k],
        t["frontal"][k],
        t["toward"][k],
    ]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, code = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, r[ix], 0, "both", True))
    for label, threshold, delay in [
        ("danger", 0.5, "threat"),
        ("window", 0.25, "response"),
        ("ally_hit", 0.2, "assist"),
        ("strike", 0.4, "response"),
    ]:
        truth = t[label][k]
        for name, n, ref in [("simple", 12, "p"), ("simple_body", 14, "facing")]:
            pred = np.zeros(len(k))
            for tr, te in splits:
                z = x[tr[code], :n]
                y = truth[tr[code]]
                reg = 4 * np.eye(n)
                reg[0, 0] = 0
                w = np.zeros(n)
                for _ in range(10):
                    q = expit(z @ w)
                    step = np.linalg.solve((z.T * (q * (1 - q))) @ z + reg, z.T @ (q - y) + reg @ w)
                    w -= step
                    if np.linalg.norm(step) < 1e-8:
                        break
                pred[te[code]] = expit(x[te[code], :n] @ w)
            t[name + "_" + label] = np.zeros(len(t["r"]))
            t[name + "_" + label][k] = pred
            a = (pred - truth) ** 2
            b = (p[ref][label][k] - truth) ** 2
            rows.append(
                dict(
                    test="compact",
                    scope="seen",
                    model=name,
                    ref=ref,
                    label=label,
                    n=len(k),
                    rate=truth.mean(),
                    a=a.mean(),
                    b=b.mean(),
                    **boot(b - a),
                )
            )
            candidates = np.flatnonzero(pred >= threshold)
            if len(candidates) < 10:
                continue
            q = candidates[first(r[candidates], t["clock"][k[candidates]], pred[candidates])]
            hit = truth[q]
            lag = t[delay][k[q]][hit]
            rows.append(
                dict(
                    test="alert",
                    scope=str(threshold),
                    label=label,
                    model=name,
                    n=len(q),
                    a=hit.sum(),
                    b=pred[q].mean(),
                    rate=hit.mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    half=(lag > 32).sum(),
                    second=(lag > 64).sum(),
                    **bootstrap(d, r[q])(hit - pred[q]),
                )
            )


def solve(rows):
    d, z, ev, fall, killer, gun, t, x, v, shots, heard, fire, outgoing, others, dist = base()
    raw = sounds(z, t, ev, x, heard)
    mat, forms, _ = design(d, z, ev, t, x, v, shots, heard, others, dist, raw)
    np.testing.assert_allclose(mat[:, 8], t["age"] / 64)
    mat[:, 8] = 0
    y, delay, _, _ = labels(d, z, ev, fall, killer, gun, t, fire, outgoing)
    t.update(y, **delay, shot_recent=t["shots"] > 0)
    chosen, personal = contact(t, x, v)
    crew = ally_state(t, x, v, others, chosen, shots, heard)
    facing, rotated, old, quantized, broad = body_orientation(t, x, chosen)
    path = lines(d, z, t, x, fall)

    def project(j):
        return np.c_[
            path[:, j : j + 2], path[:, j] & t["track"], path[:, j] & t["shot_recent"], path[:, j] & t["shared"]
        ]

    mats = [mat[:, forms["full"]]]
    models = {"base": np.arange(mats[0].shape[1])}

    def add(key, parent, feat):
        start = sum(g.shape[1] for g in mats)
        models[key] = np.r_[models[parent], start : start + feat.shape[1]]
        mats.append(feat)

    add("personal", "base", np.c_[personal, t["line"]])
    add("team", "personal", crew["team"])
    add("motion", "team", project(1))
    add("reverse", "team", project(3))
    add("stale", "team", project(5))
    for key in ("shared", "swap", "prior", "general"):
        add("p" if key == "shared" else key, "motion", crew[key])
    add("facing", "p", facing)
    add("rotated", "p", rotated)
    add("old", "p", old)
    add("binned", "p", quantized)
    add("broad", "p", broad)
    add("combined", "facing", old)
    add(
        "focused",
        "facing",
        np.c_[
            t["frontal"] & t["loud"],
            t["frontal"] & t["close"],
            t["frontal"] & t["shared"],
            t["frontal"] & t["projected"],
        ],
    )
    matrix = np.column_stack(mats)
    assert np.isfinite(matrix).all()
    names = ("hit", "deal", "win", "back", "late", "early")
    extra = outcomes(ev, t, chosen)
    t.update(extra)
    if not np.array_equal(t["seen"], t["line"]):
        assert (~t["line"] | t["seen"]).all()
    broad = {key: t[key] for key in (*names, "safe")}
    narrow = {key: val for key, val in extra.items() if key != "safe"}
    targets = {**broad, **narrow}
    estimates = {name: {} for name in models}
    for scope, mask in [(broad, t["r"] >= 0), (narrow, t["seen"])]:
        yy = np.column_stack(list(scope.values()))
        pred = fit(d, t["r"][mask], matrix[mask], yy[mask], models)
        for model, h in pred.items():
            allrows = np.zeros(yy.shape)
            allrows[mask] = h
            estimates[model].update(dict(zip(scope, allrows.T, strict=True)))
    for name in ("base", "p", "team", "motion", "facing", "broad"):
        for label, est in estimates[name].items():
            t[name + "_" + label] = est
    acoustic(d, t, ev, z, chosen, heard, mat, forms, personal, crew, path, facing, rows)
    compact(d, t, estimates, rows)
    np.savez_compressed(OUT / "juniperview-local.npz", **t)
    return d, t, targets, estimates


def scores(d, t, y, p, rows):
    r = t["r"]
    scopes = dict(
        all=r >= 0,
        seen=t["seen"],
        track=t["track"],
        fresh=t["seen"] & ~t["track"],
        shared=t["shared"],
        unshared=t["seen"] & ~t["shared"],
        line=t["line"],
        unseen=~t["seen"],
    )
    direct = ["hit", "deal", "back", "win", "late", "safe"]
    for key, group in scopes.items():
        k = np.flatnonzero(group)
        if len(k) < 15:
            continue
        boot = bootstrap(d, r[k])
        pairs = [("p", "base"), ("p", "motion")]
        names = ["hit", "back", "deal", "same_hit", "ally_hit"]
        if key in ("seen", "all"):
            pairs.extend(
                [
                    ("team", "personal"),
                    ("personal", "base"),
                    ("motion", "team"),
                    ("motion", "reverse"),
                    ("motion", "stale"),
                    ("p", "prior"),
                    ("p", "swap"),
                    ("p", "general"),
                    ("facing", "p"),
                    ("facing", "rotated"),
                ]
            )
            names = direct if key == "all" else list(y)
        if key == "unseen":
            names = direct
        for model, ref in pairs:
            for name in names:
                v = y[name][k]
                a = (v - p[model][name][k]) ** 2
                b = (v - p[ref][name][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=key,
                        label=name,
                        model=model,
                        ref=ref,
                        n=len(k),
                        rate=v.mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def compare(d, t, y, p, rows):
    r = t["r"]
    for name, group, mask in [
        ("shared", t["shared"], t["seen"]),
        ("aligned", t["aligned"], t["seen"]),
        ("frontal_projected", t["projected"], t["frontal"] & t["line"]),
        ("away", ~t["toward"], t["seen"]),
        ("track", t["track"], t["seen"]),
        ("frontal", t["frontal"], t["seen"]),
        ("turned_in", t["frontal"], t["track"] & ~t["prior_frontal"]),
        ("held", t["frontal"], t["track"] & t["prior_frontal"]),
        ("facing_ally", t["shared"], t["frontal"]),
        ("turn", t["turn_toward"], t["seen"]),
        ("close", t["close"], t["seen"]),
        ("loud", t["loud"], t["seen"]),
        ("projected", t["projected"], t["line"]),
        ("reverse", t["reverse"], t["line"]),
        ("stale", t["stale"], t["line"]),
        ("forecast32", t["projected32"], t["line"]),
        ("helped", t["saved"], t["seen"]),
    ]:
        k = np.flatnonzero(mask)
        if min(group[k].sum(), (~group[k]).sum()) < 10:
            continue
        stat = contrast(d, r[k], group[k])
        for label, obs in {**y, "distance": t["range"], "speed": t["speed"], "angle": t["angle"]}.items():
            rows.append(dict(test="association", scope=name, label=label, model="observed", **stat(obs[k])))
            if label in ("hit", "back", "deal", "win", "same_hit", "ally_hit", "saved"):
                rows.append(
                    dict(
                        test="association",
                        scope=name,
                        label=label,
                        model="residual",
                        **stat(obs[k] - p["team"][label][k]),
                    )
                )


def alerts(d, t, y, p, rows):
    r = t["r"]
    for name, delay, limits in [
        ("hit", "incoming", [0.50]),
        ("back", "exit", [0.35]),
        ("same_hit", "threat", [0.35, 0.5]),
        ("own_hit", "response", [0.4]),
        ("window", "response", [0.25, 0.4]),
        ("strike", "response", [0.4]),
        ("danger", "threat", [0.5, 0.65]),
        ("late", "incoming", [0.25]),
        ("ally_hit", "assist", [0.20]),
        ("saved", "assist", [0.15]),
    ]:
        for model in ("p", "base", "facing"):
            pred = p[model][name]
            for limit in limits:
                q = np.flatnonzero(pred >= limit)
                if len(q) < 8:
                    continue
                k = q[first(r[q], t["clock"][q], pred[q])]
                success = y[name][k]
                v = t[delay][k][success]
                rows.append(
                    dict(
                        test="alert",
                        scope=str(limit),
                        label=name,
                        model=model,
                        n=len(k),
                        a=success.sum(),
                        b=pred[k].mean(),
                        rate=success.mean(),
                        lead=np.median(v) / 64 if len(v) else np.nan,
                        half=(v > 32).sum(),
                        second=(v > 64).sum(),
                        **bootstrap(d, r[k])(success - pred[k]),
                    )
                )


def bearing_audit(d, t, p, y, rows):
    # Body facing is a separate proxy. Check first alerts, timing,
    # alternative encodings and controls on the at-risk visible subset.
    r = t["r"]
    seen = t["seen"]
    track = t["track"]
    center = (t["range"] <= 1250) & (t["angle"] <= 20) & t["line"]
    for scope, subset in dict(
        seen=seen,
        track=track,
        fresh=seen & ~track,
        central=center,
        no_gun=seen & ~t["loud"],
        no_step=seen & ~t["close"],
        heard=seen & t["loud"],
        solo=seen & ~t["shared"],
    ).items():
        k = np.flatnonzero(subset)
        if len(k) < 20:
            continue
        boot = bootstrap(d, r[k])
        pairs = [("facing", "p"), ("broad", "p")]
        if scope in ("seen", "track"):
            pairs.extend(
                [("binned", "p"), ("facing", "old"), ("combined", "old"), ("combined", "facing"), ("focused", "facing")]
            )
        for model, ref in pairs:
            for label in ("early", "same_hit", "safe", "back", "alone", "win", "window", "danger", "strike"):
                obs = y[label][k]
                loss = (obs - p[model][label][k]) ** 2
                old = (obs - p[ref][label][k]) ** 2
                rows.append(
                    dict(
                        test="yaw",
                        scope=scope,
                        model=model,
                        ref=ref,
                        label=label,
                        n=len(k),
                        rate=obs.mean(),
                        a=loss.mean(),
                        b=old.mean(),
                        **boot(old - loss),
                    )
                )


def rules(d, t, rows):
    r = t["r"]
    for name, mask in dict(
        seen=t["seen"],
        shared=t["shared"],
        aligned=t["aligned"],
        projected=t["projected"],
        exposed=t["line"] & ~t["projected"],
        direct=t["frontal"],
        side=t["seen"] & ~t["frontal"],
        solo=t["frontal"] & ~t["shared"],
        double=t["frontal"] & t["shared"],
        pivot=t["track"] & ~t["prior_frontal"] & t["frontal"],
    ).items():
        q = np.flatnonzero(mask)
        if len(q) < 10:
            continue
        k = q[first(r[q], t["clock"][q], -t["angle"][q])]
        boot = bootstrap(d, r[k])
        for key, delay in dict(
            hit="incoming",
            strike="response",
            window="response",
            give="response",
            danger="threat",
            denied="threat",
            back="exit",
            same_hit="threat",
            late="incoming",
            own_hit="response",
            ally_hit="assist",
            saved="assist",
            safe="outgoing",
            alone="threat",
            win=None,
            break16=None,
        ).items():
            truth = t[key][k]
            detail = {}
            if delay:
                lag = t[delay][k][truth]
                detail = dict(
                    lead=np.median(lag) / 64 if len(lag) else np.nan, half=(lag > 32).sum(), second=(lag > 64).sum()
                )
            rows.append(
                dict(
                    test="rule",
                    scope=name,
                    label=key,
                    n=len(k),
                    a=truth.sum(),
                    rate=truth.mean(),
                    **detail,
                    **boot(truth.astype(float)),
                )
            )


def named(d, t, rows):
    # Assign by current personal marker and teammates' sights and torso aim.
    r = t["r"]
    for scope, mask in [("shared", t["shared"]), ("aligned", t["aligned"]), ("first", t["aligned"])]:
        k = np.flatnonzero(mask)
        if scope == "first":
            k = k[first(r[k], t["clock"][k], -t["angle"][k])]
        boot = bootstrap(d, r[k])
        for name, hit in dict(
            cover=t["cover"] <= 128,
            at_once=t["cover"] <= 8,
            first=t["cover"] == t["assist"],
            before=(t["cover"] < t["threat"]) & (t["cover"] < t["exit"]),
            later=(t["cover"] > 32) & (t["cover"] <= 128),
        ).items():
            truth = hit[k] & (t["cover"][k] <= 128)
            lag = t["cover"][k][truth]
            rows.append(
                dict(
                    test="named",
                    scope=scope,
                    label=name,
                    n=len(k),
                    a=truth.sum(),
                    rate=truth.mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    **boot(truth.astype(float)),
                )
            )


def controls(d, t, p, rows):
    from scipy.spatial.distance import cdist

    r = t["r"]
    mark = t["seen"]
    prof = np.c_[
        t["hp"] / 80,
        t["allies"] / 3,
        t["foes"] / 3,
        t["ready"] * 0.5,
        t["speed"] / 145,
        t["range"] / 700,
        t["angle"] / 30,
        t["open"] * 1.5,
        t["loud"] * 0.8,
        t["close"] * 0.6,
        t["track"] * 0.7,
        t["turn"] / 45,
        t["turn_toward"] * 0.6,
        t["shot_recent"] * 0.6,
        (t["i"] < 5) * 0.7,
    ]
    for scope, treated, ex in [
        ("side", ~t["frontal"], np.c_[t["shared"], t["projected"]]),
        ("shared", t["shared"], np.c_[t["frontal"], t["projected"]]),
        ("aligned", t["aligned"], np.c_[t["frontal"], t["projected"]]),
        ("projected", t["projected"], np.c_[t["shared"], t["frontal"]]),
    ]:
        eligible = mark & (
            t["line"] if scope == "projected" else (t["allies"] >= 2) if scope in ("shared", "aligned") else True
        )
        left = np.flatnonzero(eligible & treated)
        right = np.flatnonzero(eligible & ~treated)
        x = np.c_[prof, ex]
        cost = cdist(x[left], x[right])
        keep = (r[left, None] != r[right]) & (np.abs(t["range"][left, None] - t["range"][right]) < 400) & (cost < 1.85)
        if scope != "side":
            keep &= t["frontal"][left, None] == t["frontal"][right]
        a, b = np.where(keep)
        idx = []
        used = set()
        for k in np.argsort(cost[a, b], kind="stable"):
            j, h = left[a[k]], right[b[k]]
            if r[j] in used or r[h] in used:
                continue
            idx.append((j, h))
            used.update([r[j], r[h]])
        if len(idx) < 12:
            continue
        sel = np.asarray(idx).T.ravel()
        calc = contrast(d, r[sel], treated[sel])
        for key in (
            "hit",
            "early",
            "late",
            "danger",
            "same_hit",
            "saved",
            "own_hit",
            "ally_hit",
            "window",
            "strike",
            "win",
            "back",
            "speed",
            "loud",
            "range",
            "angle",
            "allies",
            "foes",
        ):
            rows.append(dict(test="match", scope=scope, label=key, **calc(t[key][sel])))
        for key in ("hit", "back", "win", "window", "same_hit", "saved"):
            rows.append(
                dict(
                    test="residual",
                    scope=scope,
                    label=key,
                    **calc(t[key][sel] - p["p" if scope == "side" else "team"][key][sel]),
                )
            )


def main():
    rows = []
    d, t, y, p = solve(rows)
    scores(d, t, y, p, rows)
    compare(d, t, y, p, rows)
    alerts(d, t, y, p, rows)
    bearing_audit(d, t, p, y, rows)
    rules(d, t, rows)
    named(d, t, rows)
    controls(d, t, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "juniperview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()

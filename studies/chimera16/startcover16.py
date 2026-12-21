"""One-step lateral angles and preplant coverage, development demos only.

Focus on players moving under 60 units over the preceding second, with
at least 300 units of travel remaining to the site chosen by commitgrid.
Test stepping laterally relative to current yaw, never future poses. Freeze
other players, scope, stance and smoke. Static ray checks approximate
opportunities, not legality of a move, attention or a received signal.

Labels for future views require an anchor five seconds later. Assess
samples at +1,+1.5,+2,+2.5,+3 s. No survival filter. For a lost view
both players must still live at the sample. Damage uses all anchors, up to
round end even in short rounds. First means earliest firearm damage to
or from this player, with opposite directions tied counted as neither.
Delayed labels require this first outgoing damage at ticks 64..192, with
all other cases including early hits scored as negatives.

Geometry = any lateral endpoint with an unobstructed smoke-adjusted head
or torso line to a previously unseen opponent, weighted by cutoff angles
and proximity. Peek adds shifted FOV. Controls use the longitudinal axis
or lateral shifts based on prior yaw. Velocity alone projects both players
along their last displacement with forward and reverse timing controls.
Direction describes the signed difference in lateral step rate. Named
compares gaining sight of a designated opponent. Alerts compare hit rates
at fixed call times to the highest velocity-model player. Other gains are
reference Brier minus model Brier. Intervals resample whole series at fixed
predictions. All reported comparisons are development diagnostics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitwave16 import data
from competition16 import degrees
from exactbridge16 import partners
from history16 import DEST, OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from stagekit16 import still

SHIFTS = np.array([-144.0, -64.0, 64.0, 144.0], dtype="f")


def clouds(d):
    # Keep only centers already active at a forecast clock.
    sec = d.seconds.to_numpy()
    snapshots = [[] for _ in range(len(d))]
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz") as z:
            bounds, start, end = z["rounds"], z["start"], z["end"]
        for k, sub in d.iloc[ix].groupby("round").indices.items():
            a, b = bounds[k - 1]
            events = sorted(
                [
                    (t, kind, key, v)
                    for rows, kind in [(start, "start"), (end, "end")]
                    for t, key, *v in rows
                    if a <= t <= b
                ],
                reverse=True,
            )
            active = {}
            for r in ix[sub][np.argsort(sec[ix[sub]])]:
                ts = a + 64 * sec[r]
                while events and events[-1][0] <= ts:
                    tick, kind, key, xyz = events.pop()
                    if kind == "start":
                        active[key] = (tick, xyz)
                    else:
                        active.pop(key, None)
                snapshots[r] = [xyz for tick, xyz in active.values() if ts - tick < 23 * 64]
    bank = np.full((len(d), max(map(len, snapshots)), 3), np.nan, "f")
    for r, v in enumerate(snapshots):
        if v:
            bank[r, : len(v)] = v
    bank[..., 2] += 60
    return bank


def obscured(bank, r, start, end):
    """Same fixed ellipsoid conventions as smokerays16, at shifted eyes."""
    scale = np.array([144, 144, 100], float)
    edge = (end - start) / scale
    denom = (edge**2).sum(1).clip(min=1.0e-8)
    veil = np.zeros(len(r), bool)
    for u in range(bank.shape[1]):
        z = np.flatnonzero(np.isfinite(bank[r, u, 0]) & ~veil)
        if not len(z):
            break
        off = (bank[r[z], u] - start[z]) / scale
        pos = ((off * edge[z]).sum(1) / denom[z]).clip(0, 1)
        veil[z] = ((off - pos[:, None] * edge[z]) ** 2).sum(1) <= 1
    return veil


def project(d, h):
    # Cache has only present-time features, all in development row order.
    file = OUT / "startcover-local.npz"
    if file.exists():
        with np.load(file) as z:
            if "axes" in z.files:
                np.testing.assert_array_equal(z["shifts"], SHIFTS)
                return z["lines"], z["room"]
    bank = clouds(d)
    x = h[:, -1]
    pos = x[..., :3]
    yaw = np.deg2rad(x[..., 3])
    # Lateral, longitudinal, and lateral based on one-second-old yaw.
    angles = np.stack([yaw, yaw - np.pi / 2, np.deg2rad(h[:, -3, :, 3])], axis=2)
    perpendicular = np.stack([-np.sin(angles), np.cos(angles), np.zeros_like(angles)], axis=-1)
    shoulder = pos.copy()
    eye = pos.copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    shoulder[..., 2] += 45 - 14 * x[..., 11]
    live = x[..., 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    lines = np.zeros((len(d), 10, 10, 3 * len(SHIFTS)), bool)
    room = np.zeros((len(d), 10, 3 * len(SHIFTS)), bool)
    for m, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i = np.where(live[ix])
        s = ix[a]
        for k, dist in enumerate(np.tile(SHIFTS, 3)):
            delta = dist * perpendicular[s, i, k // 4]
            ok = clear(scene, eye[s, i], eye[s, i] + delta) & clear(scene, shoulder[s, i], shoulder[s, i] + delta)
            room[s, i, k] = ok
            t, j = np.where(ok[:, None] & live[s] & rival[i])
            r = s[t]
            start = eye[r, i[t]] + delta[t]
            end = shoulder[r, j]
            see = clear(scene, start, end) | clear(scene, start, eye[r, j])
            q = np.flatnonzero(see)
            see[q] &= ~obscured(bank, r[q], start[q], end[q])
            lines[r, i[t], j, k] = see
        del scene, mesh, tri
    assert not (lines & ~room[:, :, None]).any()
    np.savez_compressed(file, axes=np.arange(3), shifts=SHIFTS, lines=lines, room=room)
    return lines, room


def opportunities(h, r, j, e, lines, view):
    """Aim from displaced endpoints. Same geometry for -1s aim placebo."""
    x = h[:, -1]
    pos = x[..., :3]
    yaw = np.deg2rad(x[r, j, 3])
    shift = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=1)
    eye = pos[r, j].copy()
    eye[:, 2] += 64 - 18 * x[r, j, 11]
    eye = eye[:, None] + shift[:, None] * SHIFTS[None, :, None]
    torso = pos[r[:, None], e].copy()
    torso[..., 2] += 45 - 14 * x[r[:, None], e, 11]
    delta = torso[:, :, None] - eye[:, None]
    dist = np.linalg.norm(delta, axis=3).clip(min=1)
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[r, -1, j, 2] > 0
    flash = view["flash"][r, -1, j] > 0
    raw = lines[r[:, None], j[:, None], e]

    def assess(lag):
        a, b = np.deg2rad(h[r, lag, j, 3:5]).T
        c, s = np.cos(a), np.sin(a)
        forward = np.stack([c * np.cos(b), s * np.cos(b), -np.sin(b)], 1)
        right = np.stack([-s, c, np.zeros_like(c)], 1)
        up = np.cross(forward, right)

        def dot(v):
            return (delta * v[:, None, None]).sum(3)

        along = dot(forward)
        side = abs(dot(right))
        height = abs(dot(up))
        wide = (side < along * 4 / 3) & (height < along * 0.75)
        narrow = (side < along * 0.45) & (height < along * 0.30)
        visible = raw & np.where(scope[:, None, None], narrow, wide) & ~flash[:, None, None]
        angle = np.rad2deg(np.arccos((along / dist).clip(-1, 1)))
        return visible, np.exp(-angle / 20 - dist / 1100) * visible

    sight, score = assess(-1)
    old, lagged = assess(-3)
    return raw, sight, score, old, lagged


def sounds(h, r, j, e):
    """Estimate step reach and identify an opponent discharge, ages 1-127.

    Only the last recorded step per half-second and last discharge per
    opponent in the preceding two seconds. No inference of listening.
    """
    from gapvoice16 import steps

    event = np.load(OUT / "demosound-local.npz")
    available = event["available"][r]
    reach = steps(h, np.arange(len(h)), event["events"][:, -4:, :, 1])
    step = (reach > 0).any(1)[r[:, None], e, j[:, None]]
    age = np.load(OUT / "fireclock-local.npz")["age"][r[:, None], e].astype(int)
    gun = age > 0
    return available, step, gun


def design(d, h, g, t):
    lines, room = project(d, h)
    player = still(g) & (g["route"][:, 0] >= 300)
    count = g["live"].reshape(len(g["r"]), 2, 5).sum(2)
    i, j = np.where(player & (count.min(1) > 0)[:, None])
    r = g["r"][i]
    side = j // 5
    e = (1 - side[:, None]) * 5 + np.arange(5)
    a = side[:, None] * 5 + (j[:, None] + np.arange(1, 5)) % 5
    idx = np.arange(len(r))
    z = r[:, None]
    u = j[:, None]
    x = h[:, -1]
    live = x[..., 5] > 0
    valid = live[z, e]
    pos = x[..., :3]
    view = np.load(OUT / "pastview-local.npz")
    now = view["possible"][:, -1]
    old = view["possible"][:, -3]
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(-1)
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0) & (view["flash"][:, -1] <= 0)
    shot = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    face = np.exp(-degrees(x) / 20)
    gap = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    near = np.exp(-gap[z, u, e] / 900) * valid
    focus = face[z, u, e] * near
    reverse = face[z, e, u] * near
    direct = now[z, u, e]
    facing = now[z, e, u]
    unseen = valid & ~direct
    time = d.seconds.to_numpy()[r]
    kit = ready[r, j]
    motion = g["stride"][i, :, j]
    end = g["step"][i, 0, -1, j]
    action = g["signals"][i, 1, j]
    team = (x[..., 5:8] * live[..., None]).reshape(len(x), 2, 5, 3).sum(2)
    own = team[r, side] - team[r, 1 - side]
    base = np.c_[
        side,
        count[i],
        own,
        time,
        g["confidence"][i],
        x[r, j, 5],
        x[r, j, 7],
        g["carrier"][i, j],
        g["route"][i, :, j],
        g["align"][i, 0, j, 0],
        motion,
        end,
        kit,
        item[r, j] == 1,
        action,
        near.max(1),
        focus.max(1),
        reverse.max(1),
        (reverse * focus).max(1),
        direct.any(1),
        facing.any(1),
        wall[z, u, e].any(1),
        old[z, u, e].any(1),
        (shot[z, e] * near).max(1),
    ]
    # Extrapolate both players using the preceding 0.5s as a comparison.
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    edge = 5 * u + e % 5
    forward = grid[z, edge, 0, :, 1, 1].any(2) & unseen
    backward = grid[z, edge, 1, :, 1, 1].any(2) & unseen
    velocity = np.c_[
        forward.any(1),
        (focus * forward).max(1),
        (near * forward).max(1),
        backward.any(1),
        (near * backward).max(1),
        room[r, j, :4].sum(1),
    ]
    raw, sight, score, old_s, old_q = opportunities(h, r, j, e, lines[..., :4], view)
    can = raw.any(2) & unseen
    peek = sight.any(2) & unseen
    q = score.max(2) * unseen

    def summarize(mask, strength):
        p = mask.any(2) & unseen
        return np.c_[
            p.any(1),
            p.sum(1),
            (strength.max(2) * unseen).max(1),
            ((mask[:, :, 1:3].any(2)) & unseen).any(1),
            (p * near).max(1),
        ]

    geo = np.c_[can.any(1), (can * near).max(1), (focus * can).max(1), (reverse * can).max(1)]

    def axis(k):
        hypothetical = lines[z, u, e, k : k + 4].any(2) & unseen
        return np.c_[
            hypothetical.any(1),
            (hypothetical * near).max(1),
            (focus * hypothetical).max(1),
            (reverse * hypothetical).max(1),
        ]

    axial = axis(4)
    historical = axis(8)
    step = summarize(sight, score)
    lag = summarize(old_s, old_q)
    # Living teammate pressure on the same opponent. Treat previous aim
    # as a timing control and cycle assignments among surviving enemies.
    ally = a[:, :, None]
    enemy = e[:, None, :]
    row = r[:, None, None]
    good = live[z, a]

    def cover(visor, angle):
        closeness = np.exp(-gap[row, ally, enemy] / 1000)
        watching = angle[row, ally, enemy]
        exposed = visor[row, ally, enemy]
        prepared = ready[z, a][:, :, None] & good[:, :, None]
        strength = closeness * (0.4 + 0.6 * watching) * prepared * (0.2 + 0.8 * exposed)
        return strength.max(1) * valid

    strength = cover(now, face)
    past = h[:, -1].copy()
    past[..., 3:5] = h[:, -3, :, 3:5]
    lag_cover = cover(now, np.exp(-degrees(past) / 20))
    rotated = g["peer"][i[:, None], e] % 5
    wrong = strength[idx[:, None], rotated] * valid
    np.testing.assert_allclose(np.sort(wrong), np.sort(strength))
    pool = np.c_[
        strength.max(1),
        strength.sum(1),
        good.sum(1),
        (now[row, ally, enemy] & good[:, :, None]).any((1, 2)),
        (shot[z, a] & good).sum(1),
    ]

    def link(s):
        return np.c_[
            (focus * s).max(1), (reverse * s).max(1), (peek * s).max(1), (q * s).max(1), (near * s * forward).max(1)
        ]

    ctrl = np.c_[base, velocity]
    direct_control = np.c_[ctrl, geo]
    full = np.c_[direct_control, step, pool]
    models = dict(
        base=base,
        velocity=ctrl,
        geometry=direct_control,
        axial=np.c_[ctrl, axial],
        old_axis=np.c_[ctrl, historical],
        omni=np.c_[ctrl, axial, geo],
        peek=np.c_[direct_control, step],
        lag=np.c_[direct_control, lag],
        pool=full,
        link=np.c_[full, link(strength)],
        earlier=np.c_[full, link(lag_cover)],
        wrong=np.c_[full, link(wrong)],
    )
    available, step_cue, gun = sounds(h, r, j, e)

    def sound_support(which):
        return np.c_[((which * near).max(1)), (which * focus).max(1), (which * reverse).max(1)]

    def linked_sound(which):
        return np.c_[(which * peek).any(1), (which * q).max(1)]

    audio = np.c_[full, sound_support(step_cue), sound_support(gun)]
    models.update(
        audio=audio,
        specific=np.c_[audio, linked_sound(step_cue), linked_sound(gun)],
        placebo=np.c_[audio, linked_sound(step_cue[idx[:, None], rotated]), linked_sound(gun[idx[:, None], rotated])],
    )
    meta = dict(
        step_reach=(peek & step_cue).any(1),
        enemy_shot=(peek & gun).any(1),
        available=available,
        blocked=~wall[z, u, e].any(1),
        open_both=room[r, j, :4].all(1),
        sides=sight & unseen[..., None],
        i=i,
        r=r,
        j=j,
        e=e,
        a=a,
        current=direct,
        peek=peek,
        raw=can,
        q=q,
        focus=focus,
        strength=strength,
        wrong=wrong,
        forward=forward,
        no_sight=~direct.any(1),
        possible=peek.any(1),
        guarded=(strength * peek).max(1) > 0.15,
        projected=forward.any(1),
        adv=motion[:, -1] > 0,
        side=side,
        view=view["possible"],
    )
    return models, meta


def outcomes(h, t, m):
    i, r, j, e = m["i"], m["r"], m["j"], m["e"]
    nxt = t["after"][i]
    linked = nxt >= 0
    ok = np.flatnonzero(linked)
    np.testing.assert_array_equal(h[nxt[ok], 6, j[ok]], h[r[ok], -1, j[ok]])
    sight = m["view"][nxt[:, None, None], np.arange(5)[None, :, None], j[:, None, None], e[:, None, :]]
    live = h[nxt[:, None, None], np.arange(8, 13)[None, :, None], e[:, None, :], 5] > 0
    active = h[nxt[:, None], 8:13, j[:, None], 5].reshape(len(r), 5) > 0
    valid = live & active[:, :, None] & linked[:, None, None]
    assert not (sight & linked[:, None, None] & ~valid).any()
    gain = sight & valid & ~m["current"][:, None]
    lost = ~sight & valid & m["current"][:, None]
    dist = np.linalg.norm(h[nxt, 8:13, j, :2] - h[r, -1, j, None, :2], axis=2)
    start = (dist >= 80) & active & linked[:, None]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    outgoing = gun[r[:, None], j[:, None], e]
    incoming = gun[r[:, None], e, j[:, None]]
    out = np.where(outgoing > 0, outgoing, 999)
    inc = np.where(incoming > 0, incoming, 999)
    hit = (out < inc.min(1)[:, None]) & (out <= 192)
    hurt = (inc < out.min(1)[:, None]) & (inc <= 192)
    advance = t["aim"][i, j]
    y = dict(
        delayed=(hit.any(1) & (out.min(1) >= 64)),
        gain=gain.any((1, 2)),
        moved_gain=(gain & start[:, :, None]).any((1, 2)),
        moved=start.any(1),
        hit=hit.any(1),
        hurt=hurt.any(1),
        advance=advance,
    )
    m.update(
        sight_sample=gain,
        may_move=start,
        active=active,
        linked=linked,
        new=gain.any(1),
        new_move=(gain & start[:, :, None]).any(1),
        lost=lost.any((1, 2)),
        out=out,
        inc=inc,
    )
    return y


def fits(d, r, models, y, m):
    """Held-map/team/event ridge, jointly estimate each outcome on identical folds.

    Share train-only normalization and Gram matrices across nested fits.
    No calibration data or downstream holdout predictions are used.
    """
    n = len(load_forecasts()[0])
    groups = [
        (np.ones(len(r), bool), ["hit", "hurt", "advance", "win", "delayed"]),
        (m["linked"], ["gain", "moved_gain", "moved"]),
        (m["linked"] & ~m["no_sight"], ["lost"]),
    ]
    result = {}
    for use, labels in groups:
        target = np.column_stack([y[k][use] for k in labels]).astype(float)
        unique = np.unique(r[use])
        row = np.searchsorted(unique, r[use])
        columns = {}
        cols = []
        indices = {}
        for name, b in models.items():
            ids = []
            for v in b[use].T:
                key = v.astype(float).tobytes()
                if key not in columns:
                    columns[key] = len(cols)
                    cols.append(v)
                ids.append(columns[key])
            indices[name] = np.asarray(ids)
        x = np.column_stack(cols).astype(float)
        del columns
        assert np.isfinite(x).all()
        out = {name: np.full_like(target, np.nan) for name in models}
        seen = np.zeros(len(x), int)
        for a, b in partners(d, unique, n, "both", True):
            train, test = a[row], b[row]
            seen[test] += 1
            data = x[train]
            avg = data.mean(0)
            scale = data.std(0).clip(min=0.05)
            z = (data - avg) / scale
            u = (x[test] - avg) / scale
            gram = z.T @ z
            cross = z.T @ target[train]
            mean = target[train].mean(0)
            for name, ids in indices.items():
                beta = np.linalg.solve(gram[np.ix_(ids, ids)] + 300 * np.eye(len(ids)), cross[ids])
                out[name][test] = (mean + u[:, ids] @ beta).clip(0.001, 0.999)
        assert (seen == 1).all()
        for j, label in enumerate(labels):
            result[label] = (use, {k: v[:, j] for k, v in out.items()})
    return result


def bootstrap(series):
    g = pd.factorize(series)[0]
    n = g.max() + 1
    size = np.bincount(g)
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    mass = draws @ size

    def compare(v):
        effect = np.bincount(g, v)
        lo, hi = np.quantile((draws @ effect) / mass, [0.025, 0.975])
        return dict(
            gain=v.mean(), low=lo, high=hi, positive=(effect > 0).sum(), series=n, equal_series=(effect / size).mean()
        )

    return compare


def scores(d, r, m, y, preds):
    n = len(load_forecasts()[0])
    refs = dict(
        base="base",
        velocity="base",
        geometry="velocity",
        axial="velocity",
        omni="axial",
        old_axis="velocity",
        peek="geometry",
        lag="geometry",
        pool="peek",
        link="pool",
        earlier="pool",
        wrong="pool",
        audio="pool",
        specific="audio",
        placebo="audio",
    )
    for task, (use, bank) in preds.items():
        groups = dict(
            all=r >= 0,
            core=r < n,
            extra=r >= n,
            T=m["side"] == 0,
            CT=m["side"] == 1,
            angle=m["possible"],
            hidden=m["no_sight"],
            blocked=m["blocked"],
            open_both=m["open_both"],
        )
        for scope, mask in groups.items():
            if (use & mask).sum() < 100:
                continue
            ix = mask[use]
            target = y[task][use & mask]
            diff = bootstrap(d.series.to_numpy()[r[use & mask]])
            losses = {k: (p[ix] - target) ** 2 for k, p in bank.items()}
            for key, l in losses.items():
                if scope != "all" and key not in ("geometry", "link", "wrong", "axial", "old_axis"):
                    continue
                specific = diff(l - losses["specific"])
                geo = diff(l - losses["geometry"])
                direct = diff(l - losses["peek"])
                actual = diff(l - losses["link"])
                yield dict(
                    task=task,
                    scope=scope,
                    model=key,
                    ref=refs[key],
                    n=len(l),
                    positive_labels=target.sum(),
                    rate=target.mean(),
                    forecast=bank[key][ix].mean(),
                    brier=l.mean(),
                    **diff(losses[refs[key]] - l),
                    specific_gain=specific["gain"],
                    specific_low=specific["low"],
                    specific_high=specific["high"],
                    geo_gain=geo["gain"],
                    geo_low=geo["low"],
                    geo_high=geo["high"],
                    peek_gain=direct["gain"],
                    peek_low=direct["low"],
                    peek_high=direct["high"],
                    cover_gain=actual["gain"],
                    cover_low=actual["low"],
                    cover_high=actual["high"],
                )


def audit(d, m, y):
    r = m["r"]
    for scope, mask in dict(
        all=r >= 0,
        angle=m["possible"],
        guarded=m["guarded"],
        uncovered=m["possible"] & ~m["guarded"],
        projected=m["projected"],
        initial=~m["no_sight"],
        hidden_angle=m["possible"] & m["no_sight"],
    ).items():
        z = mask & m["linked"]
        loss = z & ~m["no_sight"]
        yield dict(
            task="audit",
            scope=scope,
            n=mask.sum(),
            linked=z.sum(),
            started=y["moved"][z].sum(),
            gained=y["gain"][z].sum(),
            moved_gain=y["moved_gain"][z].sum(),
            already=loss.sum(),
            lost=m["lost"][loss].sum(),
            hit=y["hit"][mask].sum(),
            hurt=y["hurt"][mask].sum(),
            advance=y["advance"][mask].sum(),
        )
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    # First qualifying forecast in a round. Select the player and target
    # by the strongest planned angle. Keep short rounds for gun outcomes.
    ix = np.flatnonzero(m["possible"])
    order = ix[np.lexsort((-m["q"][ix].max(1), d.seconds.to_numpy()[r[ix]], rd[ix]))]
    sel = order[np.unique(rd[order], return_index=True)[1]]
    only_new = m["focus"] * ~m["current"]
    masked = m["strength"] * ~m["current"]
    for scope, chosen in dict(all=ix, first=sel).items():
        known = m["linked"][chosen]
        ref = m["q"][chosen].argmax(1)
        diff = bootstrap(d.series.to_numpy()[r[chosen[known]]])
        for name, weights in dict(planned=m["q"], facing=only_new, guard=masked).items():
            k = weights[chosen].argmax(1)
            k = np.where(weights[chosen].max(1) > 0, k, only_new[chosen].argmax(1))
            new = m["new"][chosen, k]
            gain = diff((m["new"][chosen, ref].astype(int) - new)[known])
            out = m["out"][chosen, k]
            inc = m["inc"][chosen, k]
            anyhit = np.minimum(out, inc)
            yield dict(
                task="named",
                scope=scope,
                model=name,
                n=len(chosen),
                linked=known.sum(),
                different=(k != ref).sum(),
                gained=new.sum(),
                moved_gain=m["new_move"][chosen, k].sum(),
                hit=((out < inc) & (out <= 192)).sum(),
                hurt=((inc < out) & (inc <= 192)).sum(),
                contact=(anyhit <= 192).sum(),
                one_second=((anyhit >= 64) & (anyhit <= 192)).sum(),
                **gain,
            )


def direction(d, h, t, m):
    """One-sided openings and the actual lateral displacement of the focal.

    The opportunity exists on exactly one side. Test agreement on the first
    sample 1..3 seconds later with >40 lateral units relative to the cutoff
    yaw, including a control where space exists on both sides at both radii.
    No step or a terminal event before a qualifying step earns zero; report
    those denominators and missing links separately. Compare with direction
    over the preceding 0.5 seconds. This is retrospective, not a policy.
    """
    r, j = m["r"], m["j"]
    nxt = t["after"][m["i"]]
    yaw = np.deg2rad(h[r, -1, j, 3])
    axis = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    origin = h[r, -1, j, :2]
    later = h[nxt, 8:13, j, :2]
    signed = ((later - origin[:, None]) * axis[:, None]).sum(2)
    crossed = (abs(signed) > 40) & m["active"] & m["linked"][:, None]
    turn = np.sign(signed[np.arange(len(r)), crossed.argmax(1)]) * crossed.any(1)
    trend = ((origin - h[r, -2, j, :2]) * axis).sum(1)
    active = m["sides"]
    neg = active[:, :, :2].any((1, 2))
    pos = active[:, :, 2:].any((1, 2))
    pred = pos.astype(int) - neg.astype(int)
    candidate = pos ^ neg
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    same = turn * pred > 0
    opposite = turn * pred < 0
    aligned = signed * pred[:, None] > 40
    seen = (m["sight_sample"] & m["peek"][:, None, :]).any(2)
    gain = (aligned & seen).any(1)
    against = ((signed * pred[:, None] < -40) & seen).any(1)
    for scope, mask in dict(
        step=m["step_reach"],
        gun=m["enemy_shot"],
        step_only=m["step_reach"] & ~m["enemy_shot"],
        gun_only=m["enemy_shot"] & ~m["step_reach"] & m["available"],
        neither=~(m["step_reach"] | m["enemy_shot"]) & m["available"],
        all=r >= 0,
        open_both=m["open_both"],
        stationary=abs(trend) <= 5,
        stationary_both=(abs(trend) <= 5) & m["open_both"],
        prior_away=trend * pred < -5,
        T=j < 5,
        CT=j >= 5,
        covered=m["guarded"],
    ).items():
        ix = np.flatnonzero(candidate & mask)
        order = ix[np.lexsort((-m["q"][ix].max(1), d.seconds.to_numpy()[r[ix]], rd[ix]))]
        first = order[np.unique(rd[order], return_index=True)[1]]
        for model, sel in dict(every=ix, first=first).items():
            ok = sel[m["linked"][sel]]
            if len(ok) < 15:
                continue
            diff = bootstrap(d.series.to_numpy()[r[ok]])
            yield dict(
                task="direction",
                scope=scope,
                model=model,
                n=len(sel),
                linked=len(ok),
                same=same[ok].sum(),
                opposite=opposite[ok].sum(),
                neutral=(turn[ok] == 0).sum(),
                aligned_sight=gain[ok].sum(),
                reverse_sight=against[ok].sum(),
                **diff(same[ok].astype(int) - opposite[ok]),
            )


def calls(d, r, y, pred, m):
    """Choose one near-rest player per round for a forecast of dealing
    firearm damage before taking any, in three seconds. Compare selection
    and call timing across models separately. No future choice of speaker.
    """
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    bank = pred["hit"][1]
    selected = {}
    for name in ("base", "velocity", "axial", "geometry", "omni", "link"):
        order = np.lexsort((-bank[name], r))
        rows = order[np.unique(r[order], return_index=True)[1]]
        winner = np.full(len(d), -1)
        winner[r[rows]] = rows
        selected[name] = winner
    for name, winner in selected.items():
        for threshold in (0.2, 0.3, 0.4):
            first = winner[winner >= 0]
            ix = first[bank[name][first] >= threshold]
            order = ix[np.lexsort((clock[ix], rd[ix]))]
            chosen = order[np.unique(rd[order], return_index=True)[1]]
            if len(chosen) < 25:
                continue
            other = selected["velocity"][r[chosen]]
            diff = bootstrap(d.series.to_numpy()[r[chosen]])
            hit = y["hit"][chosen]
            lag = m["out"][chosen].min(1)
            yield dict(
                task="alert",
                scope=str(threshold),
                model=name,
                ref="velocity",
                n=len(chosen),
                rounds=np.unique(rd).size,
                hit=hit.sum(),
                hurt=y["hurt"][chosen].sum(),
                rate=hit.mean(),
                forecast=bank[name][chosen].mean(),
                one_second=(hit & (lag >= 64)).sum(),
                different=(chosen != other).sum(),
                alt_hit=y["hit"][other].sum(),
                **diff(hit.astype(int) - y["hit"][other]),
            )


def main():
    d, h, _, _ = development()
    g, t = data()
    models, m = design(d, h, g, t)
    y = outcomes(h, t, m)
    y["lost"] = m["lost"]
    y["win"] = d.win.to_numpy()[m["r"]] == (m["j"] < 5)
    rows = [*audit(d, m, y), *direction(d, h, t, m)]
    print(pd.DataFrame(rows).iloc[:7, :12].to_string(index=False), flush=True)
    pred = fits(d, m["r"], models, y, m)
    table = pd.DataFrame([*rows, *calls(d, m["r"], y, pred, m), *scores(d, m["r"], m, y, pred)])
    table.round(9).to_csv(OUT / "startcover.csv", index=False)
    print(
        table.query("scope=='all' and model in ['peek','link']")[["task", "model", "brier", "gain", "low", "high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

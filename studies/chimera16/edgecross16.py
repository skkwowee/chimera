"""Potential crossfire at four lateral endpoints, all development anchors.

Incoming rays run from fixed opponents' eyes to both torso and head at
one hypothetical shifted focal position. Require clear paths at both
movement heights and apply the current smoke ellipsoid on the torso ray.
No guarantee of traversability, attention, hearing or actual perception.
Opponent stance, direction, scope, kit and flash state stay fixed.

Several visible enemies at separate endpoints need not pose a crossfire.
Compare multiple distinct threats at any endpoints vs the same position,
then require divergent bearings as seen by that moving player. All inputs
stop at the forecast clock. Later views and damage are labels only.

A threat passes the estimated field of view, unflashed and loaded gun
checks. A wide pair subtends at least 45 horizontal degrees at a common
endpoint. Verification refers to the single widest pair. Dual damage in
the audit allows any pair. Firearm outcomes use ticks 1..192. Hurt means
taking firearm damage before dealing it, with ties counted for neither.
First is the unique next death within that interval to an enemy still
alive at the death. A trade requires a different living teammate killing
that enemy within 1..128 more ticks of the same round. These death labels
cover all weapons. Only future sight requires the five-second linked
snapshot, sampled from +1 to +3 s every half-second, including terminal
cases as negatives when a player has died at the sample.

Brier gains are reference minus model. Angular, matched and further
comparisons use the row loss minus each respective model loss. The
contrast rows instead give wide minus control means. Intervals resample
series at fixed predictions and matches. Results are exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import DEST, OUT, development, load_forecasts, windows
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import SHIFTS, bootstrap, clouds, obscured
from value16 import future


def cast(d, h):
    file = OUT / "edgecross-local.npz"
    if file.exists():
        with np.load(file) as z:
            np.testing.assert_array_equal(z["shifts"], SHIFTS)
            return z["lines"], z["room"]
    bank = clouds(d)
    x = h[:, -1]
    yaw = np.deg2rad(x[..., 3])
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=-1)
    torso = x[..., :3].copy()
    eye = torso.copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    torso[..., 2] += 45 - 14 * x[..., 11]
    live = x[..., 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    lines = np.zeros((len(d), 10, 10, len(SHIFTS)), bool)
    room = np.zeros((len(d), 10, len(SHIFTS)), bool)
    for m, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i = np.where(live[ix])
        s = ix[a]
        for k, dist in enumerate(SHIFTS):
            delta = dist * side[s, i]
            ok = clear(scene, eye[s, i], eye[s, i] + delta) & clear(scene, torso[s, i], torso[s, i] + delta)
            room[s, i, k] = ok
            t, j = np.where(ok[:, None] & live[s] & rival[i])
            r = s[t]
            start = eye[r, j]
            end = torso[r, i[t]] + delta[t]
            see = clear(scene, start, end) | clear(scene, start, eye[r, i[t]] + delta[t])
            q = np.flatnonzero(see)
            see[q] &= ~obscured(bank, r[q], start[q], end[q])
            lines[r, i[t], j, k] = see
        del scene, mesh, tri
    assert not (lines & ~room[:, :, None]).any()
    np.savez_compressed(file, shifts=SHIFTS, lines=lines, room=room)
    return lines, room


def cone(delta, direction, narrow):
    yaw, pitch = np.deg2rad(direction).T
    c, s = np.cos(yaw), np.sin(yaw)
    forward = np.stack([c * np.cos(pitch), s * np.cos(pitch), -np.sin(pitch)], 1)
    right = np.stack([-s, c, np.zeros_like(c)], 1)
    along = (delta * forward).sum(1)
    side = abs((delta * right).sum(1))
    high = abs((delta * np.cross(forward, right)).sum(1))
    angle = np.rad2deg(np.arccos((along / np.linalg.norm(delta, axis=1).clip(min=1)).clip(-1, 1)))
    visible = (side < along * np.where(narrow, 0.45, 4 / 3)) & (high < along * np.where(narrow, 0.30, 0.75))
    return visible, angle


def coverage(h, r, f, e, lines, ready, clear_flash):
    # Only materialize endpoints that pass the ray check.
    row, k, q = np.where(lines[r[:, None], f[:, None], e])
    u, i, j = r[row], f[row], e[row, k]
    x = h[:, -1]
    eye = x[u, j, :3].copy()
    eye[:, 2] += 64 - 18 * x[u, j, 11]
    target = x[u, i, :3].copy()
    target[:, 2] += 45 - 14 * x[u, i, 11]
    yaw = np.deg2rad(x[u, i, 3])
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=1)
    delta = target + SHIFTS[q, None] * side - eye
    distance = np.linalg.norm(delta, axis=1)
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[u, -1, j, 2] > 0
    visible, angle = cone(delta, x[u, j, 3:5], scope)
    old, lag = cone(delta, h[u, -3, j, 3:5], scope)

    def expand(vals):
        out = np.zeros((len(r), 5, 4), dtype=vals.dtype)
        out[row, k, q] = vals
        return out

    point = expand(np.arctan2(-delta[:, 1], -delta[:, 0]))
    sight = visible & clear_flash[u, j]
    able = sight & ready[u, j]
    prior = old & clear_flash[u, j] & ready[u, j]
    strength = np.exp(-distance / 1000 - angle / 20)
    return dict(
        ray=expand(np.ones(len(row), bool)),
        sight=expand(sight),
        able=expand(able),
        locked=expand(able & (angle <= 15)),
        old=expand(prior),
        bearing=point,
        strength=expand(strength * able),
        old_strength=expand(np.exp(-distance / 1000 - lag / 20) * prior),
    )


def joint(v, c):
    """Count distinct threats pooled, then require a common endpoint.

    Bearings measured at the moved player's endpoint in horizontal plane.
    No path or endpoint selection uses hits.
    """
    a, b = np.triu_indices(5, 1)
    subset = np.flatnonzero(v.any(2).sum(1) >= 2)
    both = c["bearing"][subset]
    arc = abs((both[:, a] - both[:, b] + np.pi) % (2 * np.pi) - np.pi)
    pair = v[subset][:, a] & v[subset][:, b]
    spread = np.zeros(len(v))
    spread[subset] = np.rad2deg((arc * pair).max((1, 2)))
    same = v.sum(1).max(1)
    count = v.any(2).sum(1)
    return count, same, spread


def design(d, h):
    from gapfresh16 import rotate

    lines, room = cast(d, h)
    x = h[:, -1]
    pos = x[..., :3]
    live = x[..., 5] > 0
    count = live.reshape(len(d), 2, 5).sum(2)
    r, f = np.where(live)
    side = f // 5
    e = (1 - side[:, None]) * 5 + np.arange(5)
    a = side[:, None] * 5 + (f[:, None] + np.arange(1, 5)) % 5
    i = np.arange(len(r))
    z = r[:, None]
    j = f[:, None]
    kit = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (kit[..., 0] >= 4) & (kit[..., 1] > 0) & (kit[..., 2] == 0)
    cache = np.load(OUT / "pastview-local.npz")
    flash = cache["flash"][:, -1] <= 0
    c = coverage(h, r, f, e, lines, ready, flash)
    valid = live[z, e]
    now = cache["possible"][:, -1]
    prior = cache["possible"][:, -5:-1].any(1)
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3)
    sight = now[z, e, j]
    aimed = sight & ready[z, e]
    unseen = ~sight & valid
    pooled, same, spread = joint(c["able"], c)
    fresh, new_same, new_angle = joint(c["able"] & unseen[:, :, None], c)
    tight, tight_same, tight_spread = joint(c["locked"], c)
    pure, unfiltered, _ = joint(c["ray"], c)
    gap = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
    face = np.exp(-degrees(x) / 18)
    near = np.exp(-gap[z, e, j] / 950) * valid
    inbound = near * face[z, e, j]
    outbound = near * face[z, j, e]
    gun = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    stride = np.linalg.norm(np.diff(h[:, -3:, :, :3], axis=1), axis=3)
    team = (x[..., 5:8] * live[..., None]).reshape(len(d), 2, 5, 3).sum(2)
    speed = stride.sum(1)
    future = np.load(OUT / "projectray-local.npy", mmap_mode="r")[:, :, :, 0, 1]
    forward = future[z, e, j]
    projected = forward & unseen
    pre = ~x[:, :, 13].any(1)
    # Current direct exposure and .5s extrapolation are always controlled.
    base = np.c_[
        side,
        pre[r],
        d.seconds.to_numpy()[r],
        count[r, side],
        count[r, 1 - side],
        team[r, side] - team[r, 1 - side],
        x[r, f, 5:8],
        ready[r, f],
        flash[r, f],
        gun[r, f],
        stride[r, :, f],
        speed[r, f] < 60,
        (near * speed[z, e]).max(1),
        near.max(1),
        near.sum(1),
        inbound.max(1),
        outbound.max(1),
        inbound.sum(1),
        (inbound * outbound).max(1),
        (gun[z, e] * near).max(1),
        wall[z, e, j].sum(1),
        sight.sum(1),
        now[z, j, e].sum(1),
        aimed.sum(1),
        prior[z, e, j].sum(1),
        (aimed * inbound).max(1),
        (sight * near).max(1),
        projected.sum(1),
        (projected * inbound).max(1),
        (projected * near).max(1),
        room[r, f, :4].sum(1),
    ]
    threat = c["strength"].max(2)
    strength = threat.max(1)
    mask = c["able"].any(2)
    # Give single-angle baseline the maximum and shortest exposure,
    # without second-best (or other multiplicity) information.
    single = np.c_[
        base,
        pure > 0,
        pooled > 0,
        tight > 0,
        fresh > 0,
        strength,
        (mask * near).max(1),
        (mask * outbound).max(1),
        (threat * unseen).max(1),
        c["able"][:, :, 1:3].any((1, 2)),
    ]
    count_only = np.c_[
        np.maximum(pure - 1, 0),
        pooled >= 2,
        tight >= 2,
        fresh >= 2,
        threat.sum(1) - strength,
        np.sort(threat, axis=1)[:, -2],
    ]
    co = np.c_[unfiltered >= 2, same >= 2, new_same >= 2, tight_same >= 2, np.sort(c["strength"], axis=1)[:, -2].max(1)]
    angle = np.c_[spread / 90, spread >= 45, new_angle >= 45, tight_spread >= 45]
    old, old_same, old_spread = joint(c["old"], c)

    def cover(view, angles):
        # Compute frozen ally access to each actual opponent. All methods
        # see pooled teammate capacity before binding to the forecast threat.
        ally = a[:, :, None]
        target = e[:, None, :]
        row = r[:, None, None]
        able = ready[row, ally] & flash[row, ally] & live[row, ally]
        see = view[row, ally, target] & able & valid[:, None, :]
        d0 = np.exp(-gap[row, ally, target] / 1000)
        pressure = d0 * (0.25 + 0.75 * angles[row, ally, target]) * see
        return pressure.max(1), see.any(1)

    guard, observed = cover(now, face)
    other = rotate(live)[z, e] % 5

    def assign(v, watch):
        return np.c_[
            (v * threat).max(1),
            (v * inbound).max(1),
            (watch & mask).sum(1),
            ((~watch) & mask).sum(1) >= 2,
            (v * sight).max(1),
        ]

    both = np.c_[single, count_only, co]
    angular = np.c_[both, angle]
    team_ctrl = np.c_[angular, guard.max(1), guard.sum(1), observed.sum(1), (live[z, a] & ready[z, a]).sum(1)]
    forms = dict(
        base=base,
        single=single,
        pooled=np.c_[single, count_only],
        same=both,
        angular=angular,
        lag=np.c_[both, old >= 2, old_same >= 2, old_spread / 90, old_spread >= 45],
        wide=np.c_[both, spread >= 45],
        support=team_ctrl,
        matched=np.c_[team_ctrl, assign(guard, observed)],
        rotated=np.c_[team_ctrl, assign(guard[i[:, None], other], observed[i[:, None], other])],
    )

    # Test whether a teammate's present line to one specific shooter
    # matters over direct or imminent coverage, before asking if the
    # hypothetical side-step affiliation supplies *additional* evidence.
    def active(v, w):
        return np.c_[
            (v * inbound).max(1),
            (v * sight).max(1),
            (v * near * forward).max(1),
            (w & aimed).sum(1),
            (w & forward).sum(1),
        ]

    def lateral(v, w):
        return np.c_[(threat * v).max(1), (mask & w).sum(1), (mask & ~w).sum(1) >= 2, (v * threat * unseen).max(1)]

    swapped = guard[i[:, None], other]
    fake = observed[i[:, None], other]
    direct = active(guard, observed)
    motion = np.c_[team_ctrl, direct]
    # Preserve current opponent attention and change only the binding of
    # lateral risk to cover. Temporal control faces one-second-old angles.
    latest = lateral(guard, observed)
    from perception16 import frame

    last = x.copy()
    last[..., 3:5] = h[:, -3, :, 3:5]
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 2] > 0
    prior_view = frame(last, scope)[1] & wall & ~cache["smoke"][:, -1]
    past, past_observed = cover(prior_view, np.exp(-degrees(last) / 18))
    count_opp = valid.sum(1).clip(min=1)
    uniform = np.broadcast_to(guard.sum(1)[:, None] / count_opp[:, None], valid.shape) * valid
    forms.update(
        readiness=np.c_[angular, team_ctrl[:, -1]],
        watch_only=np.c_[angular, team_ctrl[:, -4:-1]],
        direct=motion,
        alternate=np.c_[team_ctrl, active(swapped, fake)],
        earlier=np.c_[team_ctrl, active(past, past_observed)],
        further=np.c_[motion, latest],
        incorrect=np.c_[motion, lateral(swapped, fake)],
        margin=np.c_[motion, (uniform * threat).max(1), (uniform * threat * unseen).max(1)],
    )
    meta = dict(
        bearing=c["bearing"],
        r=r,
        f=f,
        e=e,
        threat=threat,
        guard=guard,
        mask=mask,
        sight=sight,
        pooled=pooled,
        same=same,
        spread=spread,
        fresh=fresh,
        new_same=new_same,
        new_angle=new_angle,
        tight_spread=tight_spread,
        tight=tight_same,
        pre=pre[r],
        rest=speed[r, f] < 60,
        open=forward.any(1),
        eligible=(count[r].min(1) >= 2),
        alternative=other,
        ready=ready[r, f],
        strength=strength,
        strain=inbound.max(1),
        response=outbound.max(1),
        health=x[r, f, 5],
        speed=speed[r, f],
        shot=gun[r, f],
        adjacent=near.max(1),
        observed=observed,
        edges=c["able"],
        covers=(observed & mask).any(1),
    )
    return forms, meta


def outcomes(d, h, m):
    r, f, e = m["r"], m["f"], m["e"]
    z = r[:, None]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]

    def timing(v):
        return np.where(v > 0, v, 999)

    received = timing(gun[z, e, f[:, None]])
    dealt = timing(gun[z, f[:, None], e])
    earliest = received.min(1)
    hurt = (earliest <= 192) & (earliest < dealt.min(1))
    hit = (dealt.min(1) <= 192) & (dealt.min(1) < earliest)
    with np.load(OUT / "outcomes-local.npz") as g:
        when = timing(g["when"]).astype(int)
        who = g["who"]
    time = when[r, f]
    killer = who[r, f]
    k = killer.clip(min=0)
    live = h[:, -1, :, 5] > 0
    kill = (time <= 192) & (killer >= 0) & (killer // 5 != f // 5) & live[r, k] & (when[r, k] > time)
    first = kill & (time == when[r].min(1)) & ((when[r] == time[:, None]).sum(1) == 1)
    helper = who[r, k]
    mate = helper.clip(min=0)
    delay = when[r, k] - time
    trade = first & (delay > 0) & (delay <= 128) & (helper >= 0) & (helper != f) & (helper // 5 == f // 5)
    trade &= live[r, mate] & (when[r, mate] > when[r, k])
    # Subsequent observations begin exactly one second after the cutoff.
    nxt = future(windows(d, h)[0])[5][r]
    linked = nxt >= 0
    b = nxt.clip(min=0)
    np.testing.assert_array_equal(h[b[linked], 6, f[linked], :6], h[r[linked], -1, f[linked], :6])
    possible = np.load(OUT / "pastview-local.npz")["possible"]
    view = possible[b[:, None, None], np.arange(5)[None, :, None], e[:, None, :], f[:, None, None]]
    twice = (view.sum(2) >= 2).any(1) & linked
    same_sources = (view[:, :, :, None] & m["edges"][:, None, :, :]).sum(2).max((1, 2)) >= 2
    assert not (same_sources & linked & ~twice).any()
    y = dict(
        hurt=hurt,
        delayed_hurt=hurt & (earliest >= 64),
        hit=hit,
        multi=((received <= 192).sum(1) >= 2),
        first=first,
        trade=trade,
        untraded=first & ~trade,
        dual_sight=twice,
    )
    m.update(
        killer=killer,
        death_time=time,
        when=earliest,
        received=received,
        linked=linked,
        twice=same_sources & linked,
        kill=kill,
        named_killer=(m["mask"] & (e == killer[:, None])).any(1) & first,
    )
    return y


def held(d, r, forms, y, m):
    """Ridge forecasts with common team, event and map exclusions.

    Sufficient statistics by demo. Estimate normalization only from
    training rows. Use identical splits for all methods within a task.
    """
    n = len(load_forecasts()[0])
    ans = {}
    ids = {}
    cols = []
    unique = {}
    for name, b in forms.items():
        values = []
        for v in b.T:
            k = v.astype(float).tobytes()
            if k not in unique:
                unique[k] = len(cols)
                cols.append(v)
            values.append(unique[k])
        ids[name] = np.array(values)
    x = np.column_stack(cols).astype(float)
    del unique, cols
    assert np.isfinite(x).all()
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()
    for rows, labels in ((r >= 0, [key for key in y if key != "dual_sight"]), (m["linked"], ["dual_sight"])):
        target = np.column_stack([y[name][rows] for name in labels]).astype(float)
        frame = r[rows]
        codes, first, tag = np.unique(group[frame], return_index=True, return_inverse=True)
        assert np.array_equal(d["map"].to_numpy()[frame], d["map"].to_numpy()[frame[first]][tag])
        size = np.bincount(tag)
        bank = x[rows]
        xx = np.zeros((len(codes), bank.shape[1] + 1, bank.shape[1] + 1))
        xy = np.zeros((len(codes), bank.shape[1] + 1, len(labels)))
        chunks = np.split(np.argsort(tag), size.cumsum()[:-1])
        for k, chunk in enumerate(chunks):
            z = np.column_stack([np.ones(len(chunk)), bank[chunk]])
            xx[k] = z.T @ z
            xy[k] = z.T @ target[chunk]
        out = {k: np.full_like(target, np.nan) for k in forms}
        seen = np.zeros(len(target), int)
        for a, b in partners(d, frame[first], n, "both", True):
            test = b[tag]
            seen[test] += 1
            gram = xx[a].sum(0)
            cross = xy[a].sum(0)
            length = gram[0, 0]
            center = gram[0, 1:] / length
            mean = cross[0] / length
            raw = gram[1:, 1:] - length * np.outer(center, center)
            scale = np.sqrt(np.maximum(np.diag(raw) / length, 0.03**2))
            z = raw / scale[:, None] / scale
            q = (cross[1:] - length * np.outer(center, mean)) / scale[:, None]
            held_x = (bank[test] - center) / scale
            for key, v in ids.items():
                coef = np.linalg.solve(z[np.ix_(v, v)] + 400 * np.eye(len(v)), q[v])
                out[key][test] = (mean + held_x[:, v] @ coef).clip(0.00001, 0.99999)
        assert (seen == 1).all() and all(np.isfinite(v).all() for v in out.values())
        for k, label in enumerate(labels):
            ans[label] = (rows, {name: val[:, k] for name, val in out.items()})
    return ans


def report(d, m, y, p):
    n = len(load_forecasts()[0])
    r = m["r"]
    refs = dict(
        base="base",
        single="base",
        pooled="single",
        same="pooled",
        angular="same",
        lag="same",
        wide="same",
        support="angular",
        readiness="angular",
        watch_only="angular",
        matched="support",
        rotated="support",
        direct="support",
        alternate="support",
        earlier="support",
        further="direct",
        incorrect="direct",
        margin="direct",
    )
    scopes = dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        pre=m["pre"],
        post=~m["pre"],
        hidden=~m["sight"].any(1),
        exposed=m["pooled"] >= 1,
        multiple=m["same"] >= 2,
    )
    for task, (use, bank) in p.items():
        for scope, mask in scopes.items():
            if scope != "all" and task not in ("hurt", "first", "untraded"):
                continue
            take = use & mask
            target = y[task][take]
            idx = mask[use]
            compare = bootstrap(d.series.to_numpy()[r[take]])
            losses = {k: (v[idx] - target) ** 2 for k, v in bank.items()}
            for key, l in losses.items():
                if scope != "all" and key not in (
                    "single",
                    "pooled",
                    "same",
                    "angular",
                    "matched",
                    "rotated",
                    "direct",
                    "further",
                    "incorrect",
                ):
                    continue
                ref = refs[key]
                beyond = compare(l - losses["further"])
                link = compare(l - losses["matched"])
                angle = compare(l - losses["angular"])
                yield dict(
                    task=task,
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=len(target),
                    labels=target.sum(),
                    rate=target.mean(),
                    forecast=bank[key][idx].mean(),
                    brier=l.mean(),
                    **compare(losses[ref] - l),
                    further_gain=beyond["gain"],
                    further_low=beyond["low"],
                    further_high=beyond["high"],
                    angle_gain=angle["gain"],
                    angle_low=angle["low"],
                    angle_high=angle["high"],
                    cover_gain=link["gain"],
                    cover_low=link["low"],
                    cover_high=link["high"],
                )


def audits(d, m, y):
    r = m["r"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    current = m["sight"].any(1)
    same = m["same"] >= 2
    wide = m["spread"] >= 45
    hidden = same & ~current
    independent = m["pooled"] >= 2
    weak = m["pooled"] == 1
    for scope, use in dict(
        all=r >= 0,
        one=weak,
        separate=independent & ~same,
        same=same,
        aligned=same & ~wide,
        wide=wide,
        wide_aimed=m["tight_spread"] >= 45,
        spread30=m["spread"] >= 30,
        divergent=m["spread"] >= 60,
        hidden_same=hidden,
        hidden_wide=hidden & wide,
        covered=same & m["covers"],
        alone=same & ~m["covers"],
        covered_wide=wide & m["covers"],
        alone_wide=wide & ~m["covers"],
        slow_wide=wide & m["rest"],
        moving_wide=wide & ~m["rest"],
    ).items():
        ix = np.flatnonzero(use)
        order = ix[np.lexsort((-m["spread"][ix], clock[ix], rd[ix]))]
        first = order[np.unique(rd[order], return_index=True)[1]]
        for mode, k in dict(all=ix, first=first).items():
            if not len(k):
                continue
            sources = m["received"][k] <= 192
            exact = (sources[:, :, None] & m["edges"][k]).sum(1).max(1) >= 2
            yield dict(
                task="audit",
                scope=scope,
                model=mode,
                n=len(k),
                rounds=len(first),
                visible=current[k].sum(),
                imminent=m["open"][k].sum(),
                hurt=y["hurt"][k].sum(),
                hit=y["hit"][k].sum(),
                multi=y["multi"][k].sum(),
                exact_dual=exact.sum(),
                linked=m["linked"][k].sum(),
                dual_sight=y["dual_sight"][k].sum(),
                same_sight=m["twice"][k].sum(),
                deaths=m["kill"][k].sum(),
                first_death=y["first"][k].sum(),
                named=m["named_killer"][k].sum(),
                traded=y["trade"][k].sum(),
                untraded=y["untraded"][k].sum(),
                late_hurt=(y["hurt"][k] & (m["when"][k] >= 64)).sum(),
            )


def comparisons(d, m, y, p):
    """Within-series matched descriptive sensitivity.

    One unique control per wide opening (where available), never same
    round. Exact match current visible-count bin and whether any forward
    torso ray opens. Minimize distance on cutoff features, including the
    held probability of first death before adding spread. Refits here are
    never conditioned on the actual outcome of these selections.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    r = m["r"]
    series = pd.factorize(d.series.to_numpy()[r])[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    units = d.seconds.to_numpy()[r]
    spread = m["spread"] >= 45
    same = m["same"] >= 2
    now = m["sight"].sum(1).clip(max=2)
    bins = series * 8 + now * 2 + m["open"].astype(int)
    baseline = p["first"][1]["same"]
    features = np.c_[
        m["health"] / 40,
        m["speed"] / 120,
        m["shot"],
        m["ready"],
        m["f"] >= 5,
        m["strength"] * 3,
        m["strain"] * 2,
        m["response"] * 2,
        m["adjacent"] * 3,
        baseline * 6,
        m["pre"],
        units / 80,
    ]
    for name, ref in dict(
        aligned=same & ~spread, single=m["pooled"] == 1, caliper=same & ~spread, close=m["pooled"] == 1
    ).items():
        left = []
        right = []
        for key in np.unique(bins[spread]):
            ix = np.flatnonzero(spread & (bins == key))
            jx = np.flatnonzero(ref & (bins == key))
            if not len(jx):
                continue
            cost = cdist(features[ix], features[jx])
            cost[rd[ix, None] == rd[jx][None, :]] = 1.0e6
            if name in ("caliper", "close"):
                cost[abs(baseline[ix, None] - baseline[jx][None, :]) > 0.10] = 1.0e6
                cost[abs(m["strength"][ix, None] - m["strength"][jx][None, :]) > 0.15] = 1.0e6
                cost[abs(m["speed"][ix, None] - m["speed"][jx][None, :]) > 75] = 1.0e6
            a, b = linear_sum_assignment(cost)
            take = cost[a, b] < 1.0e6
            left.extend(ix[a[take]])
            right.extend(jx[b[take]])
        a, b = np.array(left), np.array(right)
        assert len(np.unique(b)) == len(b) and (bins[a] == bins[b]).all() and (rd[a] != rd[b]).all()
        compare = bootstrap(series[a])
        labels = {k: y[k] for k in ("hurt", "hit", "first", "trade", "untraded", "multi")}
        labels.update(
            residual=y["first"].astype(float) - baseline,
            expected=baseline,
            strength=m["strength"],
            speed=m["speed"],
            health=m["health"],
        )
        for label, value in labels.items():
            yield dict(
                task="contrast",
                scope=label,
                model="wide",
                ref=name,
                n=len(a),
                rate=value[a].mean(),
                control=value[b].mean(),
                **compare(value[a].astype(float) - value[b]),
            )


def replies(d, m, y):
    """Retrospective only: coverage of the *actual* next killer.

    Denominator includes only windows with a unique future opening victim.
    Exclude cases where no other living ally was present or no alternative
    opposing player survives at cutoff for the assignment test. This does
    not estimate the effect of moving a helper to cover the lane.
    """
    r = m["r"]
    x = np.flatnonzero(y["first"] & m["eligible"])
    actual = m["killer"][x] % 5
    seen = m["observed"][x, actual]
    rotated = m["observed"][x, m["alternative"][x, actual]]
    assert (m["alternative"][x, actual] != actual).all()
    for scope, mask in dict(
        all=x >= 0,
        very_soon=m["death_time"][x] < 32,
        later=m["death_time"][x] >= 32,
        hidden=~m["sight"][x].any(1),
        lateral=m["pooled"][x] > 0,
    ).items():
        for name, z in dict(
            covered=seen,
            other_only=~seen & rotated,
            neither=~(seen | rotated),
            any_other=~seen & m["observed"][x].any(1),
        ).items():
            a = x[mask & z]
            if len(a):
                yield dict(
                    task="actual_killer",
                    scope=scope,
                    model=name,
                    n=len(a),
                    traded=y["trade"][a].sum(),
                    rate=y["trade"][a].mean(),
                    series=d.series.iloc[r[a]].nunique(),
                )


def validate(d, m, y):
    """Do both members of the widest eligible pair actually engage?

    Preserve first per-attacker hit times. Simultaneous fire = both first
    discharges occur by the earlier of player death and 3s and no more
    than 32 ticks apart. It does not establish an intended target.
    """
    r = m["r"]
    ix = np.flatnonzero(m["same"] >= 2)
    a, b = np.triu_indices(5, 1)
    ray = m["edges"][ix]
    angles = m["bearing"][ix]
    angle = np.rad2deg(abs((angles[:, a] - angles[:, b] + np.pi) % (2 * np.pi) - np.pi))
    candidates = ray[:, a] & ray[:, b]
    score = np.where(candidates, angle, -1)
    best = score.max(2).argmax(1)
    np.testing.assert_allclose(score.max((1, 2)), m["spread"][ix], atol=0.001)
    k, j = a[best], b[best]
    ids = m["e"][ix]
    u = np.arange(len(ix))
    source1 = ids[u, k]
    source2 = ids[u, j]
    shot = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    fire1, fire2 = shot[r[ix], source1], shot[r[ix], source2]
    before = np.minimum(m["death_time"][ix], 192)
    active = (fire1 > 0) & (fire2 > 0) & (fire1 <= before) & (fire2 <= before)
    synced = active & (abs(fire1 - fire2) <= 32)
    d1, d2 = m["received"][ix, k], m["received"][ix, j]
    both = (d1 <= before) & (d2 <= before)
    confirmed = both & (abs(d1 - d2) <= 32)
    visible = m["sight"][ix]
    seen = visible[u, k].astype(int) + visible[u, j]
    wide = m["spread"][ix] >= 45
    who = m["killer"][ix]
    exact = y["first"][ix] & ((who == source1) | (who == source2))
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r[ix]]
    for name, take in dict(
        aligned=~wide,
        wide=wide,
        hidden=wide & (seen == 0),
        single=wide & (seen == 1),
        already=wide & (seen == 2),
        tight=wide & (m["tight_spread"][ix] >= 45),
    ).items():
        order = np.flatnonzero(take)
        order = order[np.lexsort((-m["spread"][ix[order]], d.seconds.to_numpy()[r[ix[order]]], rd[order]))]
        first = order[np.unique(rd[order], return_index=True)[1]]
        for mode, v in dict(all=order, first=first).items():
            w = ix[v]
            yield dict(
                task="verification",
                scope=name,
                model=mode,
                n=len(v),
                rounds=len(first),
                fire_both=active[v].sum(),
                fire_half=synced[v].sum(),
                exact_dual=both[v].sum(),
                dual_half=confirmed[v].sum(),
                first_death=y["first"][w].sum(),
                first_timed=(y["first"][w] & (m["death_time"][w] >= 64)).sum(),
                named=exact[v].sum(),
                traded=y["trade"][w].sum(),
                hurt=y["hurt"][w].sum(),
                late_hurt=(y["hurt"][w] & (m["when"][w] >= 64)).sum(),
            )


def overlay(m, p):
    """Fixed benchmark update from held untraded victim score differences.

    Change is 0.10 times the change in summed CT risk minus T risk. These
    are additive scores, not calibrated joint event probabilities. The
    benchmark's exact zeros and ones are unchanged. No fitting to residuals.
    Retain original series, round and window weights, bootstrap series.
    """
    from gaplift16 import references
    from order16 import weights

    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    series = pd.factorize(dev.series)[0]
    size = series.max() + 1
    boot = np.random.default_rng(16).multinomial(size, np.full(size, 1 / size), 10000)
    idx = m["r"] < n
    r = m["r"][idx]
    sign = np.where(m["f"][idx] < 5, -1.0, 1.0)
    assert p["untraded"][0].all()
    score = {k: np.bincount(r, weights=sign * v[idx], minlength=n) for k, v in p["untraded"][1].items()}
    updates = [
        ("single", "base"),
        ("pooled", "single"),
        ("angular", "same"),
        ("support", "angular"),
        ("readiness", "angular"),
        ("watch_only", "angular"),
        ("support", "readiness"),
        ("support", "watch_only"),
        ("matched", "support"),
        ("rotated", "support"),
        ("matched", "rotated"),
        ("direct", "support"),
        ("direct", "alternate"),
        ("further", "direct"),
        ("incorrect", "direct"),
        ("further", "incorrect"),
    ]
    for split in ("teams", "maps"):
        for baseline, q in references(split, y, w).items():
            before = (q - y) ** 2
            for method, ref in updates:
                change = 0.10 * (score[method] - score[ref])
                updated = np.where((q > 0) & (q < 1), (q + change).clip(0, 1), q)
                loss = (updated - y) ** 2
                values = np.bincount(series, weights=w * (before - loss))
                lo, hi = np.quantile(boot @ values, [0.025, 0.975])
                yield dict(
                    task="win_" + baseline,
                    scope=split,
                    model=method,
                    ref=ref,
                    n=n,
                    brier=w @ loss,
                    gain=values.sum(),
                    low=lo,
                    high=hi,
                    positive=(values > 0).sum(),
                    series=size,
                    rate=w @ y,
                    forecast=w @ updated,
                )


def main():
    d, h, _, _ = development()
    forms, m = design(d, h)
    y = outcomes(d, h, m)
    p = held(d, m["r"], forms, y, m)
    table = pd.DataFrame(
        [
            *audits(d, m, y),
            *report(d, m, y, p),
            *comparisons(d, m, y, p),
            *replies(d, m, y),
            *validate(d, m, y),
            *overlay(m, p),
        ]
    )
    table.round(9).to_csv(OUT / "edgecross.csv", index=False)
    print(
        table.query("scope=='all' and model in ['pooled','same','angular','matched']")[
            ["task", "model", "brier", "gain", "low", "high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

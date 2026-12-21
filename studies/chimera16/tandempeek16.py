"""Can recent shots, steps or gun damage predict a swing toward a defuser?

Use every two-second clock after plant before the first live defuse, with
a live CT within 320 units. Pair each live T with the nearest such CT.
Separately take all Ts at the first live-T defuse paired to that defuser.
Study pairs without a clear line at cutoff. No conditioning on future
survival or an eventual tap. Primary models train only on clocks before
the first defuse.

Each outcome covers ticks 1..128 even if the CT releases or dies early.
Sample every 4 ticks for whether the living T acquires a static ray to
the CT's original crouch-adjusted head or torso, or both actors remain
alive and a ray opens to the actual CT. Freeze the smoke approximation
at cutoff throughout. This geometry is neither a legal movement model
nor a measure of perception. Real firearm injury is from event ticks.
The labels never supply inputs. Steps, shots and opposing gun injuries
are source records from ticks -64..-1 or -128..-65, not proven heard.
No scope, flash, ammo or kit variables in the full-tick archive.

Roll the actor's velocity for 1 s, or probe each side of yaw in 31.25-unit
increments clipped to walls at eye and torso. Check at 62.5, 125 and 250
units as in anchorangle16. Retain a 90-degree axis control. The late
direction measurement is net movement on the originally open side,
taking the final live T pose up to one second, even after release.
Duration in the retrospective table measures uninterrupted flag time.
An active hit requires the flag to be set through the preceding tick.
An active ray requires that the same flag persist at its sample.
Release requires the defender still be alive and no completed defuse
through the first tick after the original flag ended. No intent inferred.
Groups overlap within rounds. Fit pre-tap clocks only, excluding the
held map, event and both teams. Each T-clock contributes equally.
Intervals are fixed-prediction series and event bootstrap diagnostics.
The after-the-fact direction audit compares the same player before and
after the clock. It also matches onsets to other no-tap windows in
different plants from the same series using cutoff data only. Candidate
controls have no defuse within the next second. This restriction is
solely for describing timing and never enters the forecasts. The two
sides may afford different amounts of room to move. Check a subset
with at least 62.5 units of unobstructed lateral travel on both sides.
Drift is signed lateral travel by one second (world units). Predict
the signed displacement from yaw, relative bearing, prior path and room
using a ridge linear model through the origin, permitting only features
that change sign on reflection. Drift_mae compares mean absolute error.
Drift_gap instead subtracts each forecast's mean from observed travel
toward the opening, a calibration diagnostic rather than accuracy.
After observing substantial residual movement on defuse starts, test
a single directional intercept estimated from the corresponding other
onsets in each training fold (8 zero-valued pseudo-cases). Report error
against room with either the corresponding or reversed displacement.
The onset correction alone uses training onsets. Its selection followed
the aggregate inspection. Exploratory development data only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from exactbridge16 import partners
from fuseclock16 import rounds
from history16 import OUT, development
from reticlepath16 import movement
from scipy.optimize import linear_sum_assignment
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

CACHE = OUT / "tandempeek-local.npz"


def extract(d):
    with np.load(OUT / "fusecover-events-local.npz") as z:
        assert len(z["done"]) == 83
        log = z["events"]
    log = log[
        (log[:, 4] == 1)
        & (log[:, 5] == 0)
        & (log[:, 2] >= 0)
        & (log[:, 3] >= 0)
        & ((log[:, 2] // 5) != (log[:, 3] // 5))
    ]
    with np.load(OUT / "fusekit-local.npz") as z:
        clocks = dict(zip(z["r"], z["clock"], strict=True))
    data = []
    for r, plant, bomb, x, e in rounds(d):
        holes = np.flatnonzero((x == 0).all((1, 2)))
        assert (holes > 0).all() and (np.diff(holes) > 1).all()
        x[holes] = x[holes - 1]
        live = x[..., 0] > 0
        flags = (x[:, 5:, 1] > 0) & live[:, 5:]
        t0 = np.flatnonzero(flags.any(1)).min(initial=len(x))
        near = np.where(live[:, 5:], np.linalg.norm(x[:, 5:, 2:5] - bomb, axis=-1), np.inf)
        tt, aa, bb = log[log[:, 0] == r, 1:4].T
        hurt = np.zeros((len(x), 10), bool)
        hurt[tt, bb] = True
        grid = list(range(128, t0, 128))
        if t0 < len(x):
            grid.append(t0)
        for t in grid:
            if t >= len(x) or not live[t, :5].any() or (t < t0 and near[t].min() > 320):
                continue
            assert t >= 128
            j = 5 + (flags[t].argmax() if t == t0 else near[t].argmin())
            hold = int(np.cumprod(flags[t : t + 129, j - 5]).sum()) if t == t0 else 0
            released = bool(
                hold and hold < 129 and t + hold < len(x) and live[t + hold, j] and not e[t : t + hold + 1, j, 2].any()
            )
            seq = np.arange(t + 4, t + 129, 4)
            ind = seq.clip(max=len(x) - 1)
            pre = t - np.array([64, 32, 16, 0])
            cues = (
                np.concatenate([e[t - 128 : t][:, :, [4, 6]], hurt[t - 128 : t, :, None]], axis=-1)
                .reshape(2, 64, 10, 3)
                .any(1)
            )
            for i in np.flatnonzero(live[t, :5]):
                hit = (tt > t) & (tt <= t + 128) & (aa == i) & (bb == j)
                trace = x[ind][:, [i, j]].copy()
                trace[seq >= len(x), :, 0] = 0
                assert live[pre][:, [i, j]].all()
                link = ((aa == i) & (bb == j)) | ((aa == j) & (bb == i))
                prior = np.array([(link & (tt >= t - k) & (tt < t - k + 64)).any() for k in (128, 64)])
                data.append(
                    dict(
                        r=r,
                        t=t,
                        tick=plant + t,
                        clock=clocks[r] + t / 64,
                        bomb=bomb,
                        onset=t == t0,
                        control=(t0 == len(x) or t0 > t + 64),
                        i=i,
                        j=j,
                        nt=live[t, :5].sum(),
                        nc=live[t, 5:].sum(),
                        pose=x[pre][:, [i, j]],
                        cue=cues[:, [i, j]],
                        contact=prior,
                        trace=trace,
                        hold=hold,
                        released=released,
                        lead=(tt[hit] - t).min(initial=129),
                    )
                )
    z = {k: np.stack([q[k] for q in data]) for k in data[0]}
    assert len(np.unique(z["r"][z["onset"]])) == 103
    with np.load(OUT / "fuseclock-local.npz") as f:
        rows = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(z["r"], f["r"][rows])
        tap = z["onset"]
        np.testing.assert_array_equal(z["t"][tap], f["wait"][rows[tap]])
        np.testing.assert_array_equal(z["j"][tap], f["ct"][rows[tap]])
    return z


def positions(a):
    eye = a[..., 2:5].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * a[..., 7]
    body[..., 2] += 45 - 14 * a[..., 7]
    return eye, body


def views(d, z):
    frame = d.iloc[z["r"]].reset_index(drop=True).assign(seconds=z["clock"])
    smokes = clouds(frame)
    room = np.zeros((len(frame), 2))
    opened = np.zeros((len(frame), 7, 3), bool)
    ray = np.zeros((len(frame), 32, 2), bool)
    for name, k in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def trace(origin, head, chest, idx, scene=scene):
            line = clear(scene, origin, head) | clear(scene, origin, chest)
            sub = np.flatnonzero(line)
            line[sub] &= ~obscured(smokes, idx[sub], origin[sub], chest[sub])
            return line

        now = z["pose"][k, -1]
        eye, body = positions(now)
        yaw = np.deg2rad(now[:, 0, 5])
        side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=-1) * 31.25
        straight = side[:, [1, 0, 2]] * [1, -1, 0]
        v = (now[:, 0, 2:5] - z["pose"][k, -2, 0, 2:5]) * 0.5
        v[:, 2] = 0
        v *= np.minimum(1, 31.25 / np.linalg.norm(v, axis=1).clip(min=1))[:, None]
        opened[k, 0, 0] = trace(eye[:, 0], eye[:, 1], body[:, 1], k)
        for c, shift in enumerate((side, -side, straight, -straight, v, -v), 1):
            for q, delta in enumerate(list(movement(scene, eye[:, :1], body[:, :1], shift[:, None]))[1:]):
                if c <= 2 and q == 2:
                    room[k, c - 1] = np.linalg.norm(delta[:, 0], axis=1)
                opened[k, c, q] = trace(eye[:, 0] + delta[:, 0], eye[:, 1], body[:, 1], k)
        # Labels only. Frozen CT counterfactual isolates the T's motion.
        a = z["trace"][k]
        head, chest = positions(a)
        u, w = np.where(a[:, :, 0, 0] > 0)
        ray[k[u], w, 0] = trace(head[u, w, 0], eye[u, 1], body[u, 1], k[u])
        u, w = np.where((a[:, :, :, 0] > 0).all(2))
        ray[k[u], w, 1] = trace(head[u, w, 0], head[u, w, 1], chest[u, w, 1], k[u])
        del scene, mesh, tri
    return opened, ray, room


def prepare(d):
    if CACHE.exists():
        with np.load(CACHE) as f:
            if "released" in f:
                return dict(f)
    z = extract(d)
    z["opened"], z["ray"], z["room"] = views(d, z)
    np.savez_compressed(CACHE, **z)
    return z


def features(z):
    p = z["pose"]
    a = p[:, -1]
    dest = z["bomb"][:, None] - a[..., 2:5]
    dist = np.linalg.norm(dest, axis=2)
    line = a[:, 1, 2:5] - a[:, 0, 2:5]
    gap = np.linalg.norm(line, axis=1)
    yaw = np.deg2rad(a[:, 0, 5])
    side = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1)
    ang = np.arctan2(line[:, 1], line[:, 0])
    cos = np.cos(ang - yaw)
    close = np.exp(-dist / 450)
    # Speeds, gap changes, and movement relative to the current reticle.
    vel = a[:, :, 2:4] - p[:, -2, :, 2:4]
    lateral = (vel[:, 0] * side).sum(1) / 62.5
    core = np.c_[
        z["t"] / 64,
        z["nt"],
        z["nc"],
        a[:, :, 0] / 100,
        np.exp(-gap / 400),
        close,
        cos,
        np.exp((cos - 1) * 10),
        a[:, :, 7],
        np.linalg.norm(vel, axis=2),
        abs(lateral),
    ]
    for k in (0, 2):
        old = p[:, k, :, 2:5]
        delta = np.linalg.norm(z["bomb"][:, None] - old, axis=2) - dist
        dg = np.linalg.norm(old[:, 1] - old[:, 0], axis=1) - gap
        core = np.c_[core, delta, dg]
    rates = (z["opened"] * np.array([1, 0.72, 0.46])).max(2)
    motion = np.c_[core, rates[:, 5:7]]

    def geometry(k, orth):
        u, v = rates[:, k : k + 2].T
        return np.c_[np.maximum(u, v), np.minimum(u, v), (u - v) * orth]

    peek = geometry(1, lateral)
    forward = (vel[:, 0] * np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)).sum(1) / 62.5
    axis = geometry(3, forward)
    reach = peek[:, 0, None]
    sound = z["cue"].reshape(len(a), 2, -1)
    # Firing, stepping and damage reception for each member of the pair.
    # Also allow the identity of damage between these two actors to matter.
    noise = np.concatenate([sound, z["contact"][..., None]], axis=2)
    now = noise[:, 1]
    old = noise[:, 0]
    straight = np.c_[motion, peek]
    additive = np.c_[straight, now]
    return dict(
        motion=motion,
        axis=np.c_[motion, axis],
        peek=straight,
        cues=np.c_[motion, now],
        add=additive,
        lag=np.c_[straight, old, old * reach],
        placebo=np.c_[additive, old * reach],
        full=np.c_[additive, now * reach],
    )


def forecast(d, z, y):
    r = z["r"]
    bank = features(z)
    p = {name: np.zeros(y.shape) for name in bank}
    seen = np.zeros(len(r), bool)
    for train, test in partners(d, r, 0, "both", True):
        train &= ~z["onset"]
        assert not seen[test].any()
        seen[test] = True
        for k, arr in bank.items():
            x = arr[train]
            mu = x.mean(0)
            sd = x.std(0).clip(min=0.10)
            x = np.ascontiguousarray((x - mu) / sd, dtype=float)
            out = (arr[test] - mu) / sd
            for h, label in enumerate(y.T):
                m = LogisticRegression(C=0.04, solver="newton-cholesky", max_iter=80)
                m.fit(x, label[train])
                p[k][test, h] = m.predict_proba(out)[:, 1]
                assert m.n_iter_.max() < 80
    assert seen.all()
    return p


def score(rows, d, z, y, p):
    comparisons = [
        ("peek", "motion"),
        ("peek", "axis"),
        ("cues", "motion"),
        ("add", "peek"),
        ("full", "add"),
        ("full", "peek"),
        ("full", "lag"),
        ("full", "placebo"),
        ("full", "motion"),
    ]
    t = z["onset"]
    free = z["opened"][:, 1:3].any((1, 2))
    for name, mask in dict(grid=~t, onset=t, grid_side=~t & free, onset_side=t & free).items():
        r = z["r"][mask]
        frame = d.iloc[r]
        w = np.full(len(r), 1 / len(r))
        for h, task in enumerate(["frozen", "actual", "damage"]):
            target = y[mask, h]
            for model, ref in comparisons:
                if name.endswith("side") and (model, ref) not in [("full", "peek"), ("full", "add")]:
                    continue
                out = p[model][mask, h]
                error = (out - target) ** 2
                loss = (p[ref][mask, h] - target) ** 2
                gain = loss - error
                rows.append(
                    dict(
                        task=task,
                        scope=name,
                        model=model,
                        ref=ref,
                        n=len(r),
                        plants=len(np.unique(r)),
                        positive=target.sum(),
                        observed=target.mean(),
                        expected=out.mean(),
                        brier=error.mean(),
                        base=loss.mean(),
                        gain=gain.mean(),
                        **compare(frame, gain, w),
                    )
                )


def direction(z):
    a = z["pose"][:, -1, 0]
    yaw = np.deg2rad(a[:, 5])
    side = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1)
    trace = z["trace"][:, :16, 0]
    last = (trace[:, :, 0] > 0).sum(1) - 1
    end = trace[np.arange(len(trace)), last, 2:4]
    post = np.where((last >= 0)[:, None], end - a[:, 2:4], 0)
    pre = a[:, 2:4] - z["pose"][:, 0, 0, 2:4]
    left, right = z["opened"][:, 1:3].any(2).T
    sign = left.astype(int) - right.astype(int)
    before = (side * pre).sum(1) * sign
    after = (side * post).sum(1) * sign
    return sign, before, after


def audit(rows, d, z, y, p):
    sign, pre, post = direction(z)
    visible = z["opened"][:, 1:3].any((1, 2))
    onset = z["onset"]
    step = z["cue"][:, 1, 1, 1]
    fired = z["cue"][:, 1, :, 0].any(1)
    hurt = z["cue"][:, 1, :, 2].any(1)
    for scope, cut in dict(grid=~onset, onset=onset).items():
        for group, g in dict(
            all=cut | ~cut,
            step=step,
            no_step=~step,
            fire=fired,
            no_fire=~fired,
            hurt=hurt,
            no_hurt=~hurt,
            no_ct_step_or_pair_fire_hurt=~(step | fired | hurt),
        ).items():
            for side, sel in dict(open=visible, blocked=~visible).items():
                m = cut & sel & g
                if not m.any():
                    continue
                rows.append(
                    dict(
                        task="counts",
                        scope=scope,
                        model=group,
                        ref=side,
                        n=m.sum(),
                        plants=len(np.unique(z["r"][m])),
                        frozen=y[m, 0].sum(),
                        actual=y[m, 1].sum(),
                        damage=y[m, 2].sum(),
                        n_source=step[m].sum(),
                    )
                )
        for name, mask in dict(
            unique=sign != 0,
            no_pair_fire=(sign != 0) & ~fired,
            no_carry=(sign != 0) & (pre < 32),
            small_pre=(sign != 0) & (abs(pre) < 32),
        ).items():
            m = cut & mask
            r = z["r"][m]
            value = (post[m] >= 32).astype(float) - (post[m] <= -32)
            rows.append(
                dict(
                    task="direction",
                    scope=scope,
                    model=name,
                    n=m.sum(),
                    plants=len(np.unique(r)),
                    positive=(post[m] >= 32).sum(),
                    against=(post[m] <= -32).sum(),
                    prior=(pre[m] >= 32).sum(),
                    prior_away=(pre[m] <= -32).sum(),
                    frozen=y[m, 0].sum(),
                    actual=y[m, 1].sum(),
                    damage=y[m, 2].sum(),
                    gain=value.mean(),
                    **compare(d.iloc[r], value, np.full(len(r), 1 / len(r))),
                )
            )
    for name, m in dict(
        onset_hit=onset & visible & y[:, 2],
        onset_miss=onset & visible & ~y[:, 2],
        grid_hit=~onset & visible & step & fired & y[:, 2],
        grid_miss=~onset & visible & step & fired & ~y[:, 2],
    ).items():
        if not m.any():
            continue
        k = np.where(m, p["full"][:, 2], -1).argmax()
        print(
            name,
            z["r"][k],
            d.iloc[z["r"][k]][["demo", "round"]].tolist(),
            z["tick"][k],
            z["i"][k],
            z["j"][k],
            "cues",
            z["cue"][k, 1].astype(int).tolist(),
            "before/after",
            np.round([pre[k], post[k]], 1),
            "lead",
            z["lead"][k],
            "label",
            y[k].astype(int),
            "peek",
            p["peek"][k].round(3),
            "full",
            p["full"][k].round(3),
            flush=True,
        )


def signed(v):
    return (v >= 32).astype(float) - (v <= -32)


def paired(rows, d, z, y):
    sign, pre, post = direction(z)
    one = sign != 0
    room = z["room"]
    side = sign * (room[:, 0] - room[:, 1])
    free = room.min(1) > 62
    a = z["pose"][:, -1]
    xy = a[:, 0, 2:4]
    travel = np.linalg.norm(xy - z["pose"][:, 0, 0, 2:4], axis=1)
    gap = np.linalg.norm(a[:, 0, 2:5] - a[:, 1, 2:5], axis=1)
    dist = np.linalg.norm(a[:, 1, 2:5] - z["bomb"], axis=1)
    closest = (z["opened"][:, 1:3] * np.array([1, 0.72, 0.46])).max((1, 2))
    fire = z["cue"][:, 1, :, 0].any(1)
    steps = z["cue"][:, 1, 1, 1]
    # Cases and controls belong to the same series. Match one observation
    # per distinct control plant without replacement, on cutoff variables.
    feat = np.c_[
        z["t"] / 512,
        z["nt"],
        z["nc"],
        gap / 380,
        dist / 125,
        travel / 100,
        pre / 90,
        side / 150,
        closest * 2,
        fire * 1.5,
        steps * 1.5,
    ]
    series = d.series.to_numpy()[z["r"]]
    cases, shams = [], []
    for s in np.unique(series[one & z["onset"]]):
        q = np.flatnonzero(one & z["onset"] & (series == s))
        c = np.flatnonzero(one & z["control"] & (series == s) & ~np.isin(z["r"], z["r"][q]))
        if not len(c):
            continue
        ids, groups = np.unique(z["r"][c], return_inverse=True)
        cost = ((feat[q, None] - feat[c]) ** 2).sum(2)
        picks = np.stack([np.where(groups == j, cost, np.inf).argmin(1) for j in range(len(ids))], axis=1)
        left, right = linear_sum_assignment(cost[np.arange(len(q))[:, None], picks])
        cases.extend(q[left])
        shams.extend(c[picks[left, right]])
    cases, shams = map(np.asarray, (cases, shams))
    assert len(np.unique(z["r"][shams])) == len(cases) and np.all(series[cases] == series[shams])
    assert not set(z["r"][cases]) & set(z["r"][shams])
    for scope, ids, baseline in [
        ("onset", np.flatnonzero(one & z["onset"]), None),
        ("grid", np.flatnonzero(one & ~z["onset"]), None),
        ("room", np.flatnonzero(one & z["onset"] & free), None),
        ("sham", cases, shams),
    ]:
        frame = d.iloc[z["r"][ids]]
        current = signed(post[ids])
        ref = signed(pre[ids]) if baseline is None else signed(post[baseline])
        effort = current - ref
        rows.append(
            dict(
                task="paired",
                scope=scope,
                model="net",
                ref="prior" if baseline is None else "matched",
                n=len(ids),
                positive=(current > 0).sum(),
                against=(current < 0).sum(),
                prior=(ref > 0).sum(),
                prior_away=(ref < 0).sum(),
                gain=effort.mean(),
                **compare(frame, effort, np.full(len(ids), 1 / len(ids))),
            )
        )
    for name, ids in dict(case=cases, sham=shams).items():
        rows.append(
            dict(
                task="matched",
                scope=name,
                n=len(ids),
                positive=(post[ids] >= 32).sum(),
                against=(post[ids] <= -32).sum(),
                ct_range=dist[ids].mean(),
                separation=gap[ids].mean(),
                displacement=travel[ids].mean(),
                room_bias=side[ids].mean(),
                fire=fire[ids].sum(),
                n_source=steps[ids].sum(),
                frozen=y[ids, 0].sum(),
                actual=y[ids, 1].sum(),
                damage=y[ids, 2].sum(),
            )
        )
    # Sign and room are defined at cutoff. Freeze the final live pose.
    yaw = np.deg2rad(a[:, 0, 5])
    axis = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1) * sign[:, None]
    pairs = one & z["onset"]
    for ticks in [8, 16, 32, 48, 64]:
        tr = z["trace"][:, : ticks // 4, 0]
        last = (tr[:, :, 0] > 0).sum(1) - 1
        start = tr[np.arange(len(tr)), last, 2:4]
        offset = np.where(last >= 0, ((start - xy) * axis).sum(1), 0)
        if ticks == 64:
            np.testing.assert_allclose(offset, post, atol=2e-5)
        for scope, m in dict(onset=pairs, grid=one & ~z["onset"], room=pairs & free).items():
            value = offset[m]
            rows.append(
                dict(
                    task="timing",
                    scope=scope,
                    model=f"t{ticks}",
                    n=m.sum(),
                    positive=(value >= 32).sum(),
                    against=(value <= -32).sum(),
                    gain=value.mean(),
                    **compare(d.iloc[z["r"][m]], value, np.full(m.sum(), 1 / m.sum())),
                )
            )
    for name, m in dict(
        advance_hit=pairs & (post >= 32) & y[:, 2],
        advance_miss=pairs & (post >= 32) & ~y[:, 2],
        retreat=pairs & (post <= -32),
    ).items():
        if m.any():
            k = np.flatnonzero(m)[0]
            opened = np.flatnonzero(z["ray"][k, :, 1])
            print(
                name,
                z["r"][k],
                d.iloc[z["r"][k]][["demo", "round"]].tolist(),
                z["tick"][k],
                z["i"][k],
                z["j"][k],
                z["cue"][k, 1].astype(int).tolist(),
                "pre/post,room",
                np.round([pre[k], post[k], *room[k]], 2),
                "ray_tick",
                4 * (opened[0] + 1) if len(opened) else -1,
                "lead",
                z["lead"][k],
                "sign",
                sign[k],
                "hold",
                z["hold"][k],
                "released",
                z["released"][k],
                flush=True,
            )


def transfer(rows, d, z):
    # Predict signed motion on the T's lateral axis before consulting
    # which side offers a line. Fit only the pre-tap grid, then measure
    # drift toward the single clear side. Signed left and right are
    # interchangeable, using odd features without a constant.
    sign, pre, post = direction(z)
    pose = z["pose"]
    a = pose[:, -1, 0]
    xy = a[:, 2:4]
    yaw = np.deg2rad(a[:, 5])
    axis = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1)
    tr = z["trace"][:, :16, 0]
    last = (tr[:, :, 0] > 0).sum(1) - 1
    end = tr[np.arange(len(tr)), last, 2:4]
    delta = np.where(last >= 0, ((end - xy) * axis).sum(1), 0)
    np.testing.assert_allclose(delta * sign, post, atol=1e-4)
    old = ((xy[:, None] - pose[:, :3, 0, 2:4]) * axis[:, None]).sum(2)
    offset = pose[:, -1, 1, 2:4] - xy
    ct_heading = (axis * offset).sum(1) / np.linalg.norm(offset, axis=1).clip(min=1)
    bomb = z["bomb"][:, :2] - xy
    bomb_heading = (axis * bomb).sum(1) / np.linalg.norm(bomb, axis=1).clip(min=1)
    lean = np.sin(yaw[:, None] - np.deg2rad(pose[:, :3, 0, 5]))
    space = z["room"]
    bias = space[:, 0] - space[:, 1]
    turn = np.c_[old, lean, ct_heading, bomb_heading]
    room = np.c_[turn, bias, np.sign(bias), bias * (abs(old[:, -1]) < 8)]
    reach = (z["opened"][:, 1:3] * np.array([1, 0.72, 0.46])).max(2)
    diff = reach[:, 0] - reach[:, 1]
    side = np.c_[room, diff]
    now = z["cue"][:, 1].reshape(len(sign), 6)
    bank = dict(turn=turn, room=room, peek=side, cues=np.c_[side, diff[:, None] * now])
    pred = {k: np.zeros(len(sign)) for k in bank}
    change = np.zeros(len(sign))
    prior_size = np.zeros(len(sign), int)
    for train, test in partners(d, z["r"], 0, "both", True):
        other = train & z["onset"] & (sign != 0)
        train &= ~z["onset"]
        for k, x in bank.items():
            u = x / np.sqrt((x[train] ** 2).mean(0)).clip(min=0.08)
            beta = np.linalg.solve(u[train].T @ u[train] + 80 * np.eye(u.shape[1]), u[train].T @ delta[train])
            pred[k][test] = u[test] @ beta
            if k == "room":
                gap = sign[other] * (delta[other] - u[other] @ beta)
                prior_size[test] = len(gap)
                change[test] = gap.sum() / (len(gap) + 8)
    for name, mask in dict(grid=~z["onset"], onset=z["onset"]).items():
        m = mask & (sign != 0)
        group = d.iloc[z["r"][m]]
        w = np.full(m.sum(), 1 / m.sum())
        actual = post[m]
        for model, ref in [("room", "turn"), ("peek", "room"), ("cues", "peek")]:
            p = pred[model][m] * sign[m]
            q = pred[ref][m] * sign[m]
            loss = abs(actual - p)
            base = abs(actual - q)
            rows.append(
                dict(
                    task="drift_mae",
                    scope=name,
                    n=m.sum(),
                    model=model,
                    ref=ref,
                    observed=actual.mean(),
                    expected=p.mean(),
                    mae=loss.mean(),
                    base=base.mean(),
                    gain=(base - loss).mean(),
                    **compare(group, base - loss, w),
                )
            )
        for ref, val in dict(
            prior=pre[m], room=pred["room"][m] * sign[m], peek=pred["peek"][m] * sign[m], cues=pred["cues"][m] * sign[m]
        ).items():
            gap = actual - val
            rows.append(
                dict(
                    task="drift_gap",
                    scope=name,
                    n=m.sum(),
                    model="observed",
                    ref=ref,
                    observed=actual.mean(),
                    expected=val.mean(),
                    gain=gap.mean(),
                    **compare(group, gap, w),
                )
            )

        if name != "onset":
            continue
        # Exploratory. Separate correction learned strictly from other
        # onset plants outside the test map, event and both teams.
        for model, signs in dict(swing=1.0, reverse=-1.0).items():
            base = pred["room"][m] * sign[m]
            guess = base + signs * change[m]
            for label, power in [("square", 2), ("absolute", 1)]:
                loss = abs(actual - guess) ** power
                prior = abs(actual - base) ** power
                v = prior - loss
                rows.append(
                    dict(
                        task="correct_" + label,
                        scope=name,
                        n=m.sum(),
                        model=model,
                        ref="room",
                        observed=actual.mean(),
                        expected=guess.mean(),
                        base=prior.mean(),
                        error=loss.mean(),
                        min_train=prior_size[m].min(),
                        max_train=prior_size[m].max(),
                        gain=v.mean(),
                        **compare(group, v, w),
                    )
                )


def sustained(rows, d, z, y):
    # Purely retrospective. Restrict each event to the uninterrupted
    # original flag. Count a last-tick hit if the preceding tick still
    # showed the flag, so a lethal bullet is not excluded by construction.
    sign, _, move = direction(z)
    opened = z["opened"][:, 1:3].any((1, 2))
    t = z["onset"]
    hold = z["hold"]
    assert (hold[t] > 0).all() and not hold[~t].any()
    assert np.array_equal(opened[t], sign[t] != 0)
    ray = ((np.arange(4, 129, 4)[None] < hold[:, None]) & z["ray"][:, :, 1]).any(1)
    hurt = (z["lead"] <= hold) & y[:, 2]
    for name, gate in dict(
        open=opened,
        blocked=~opened,
        toward=opened & (move >= 32),
        other=opened & (move < 32),
        no_fire=opened & ~z["cue"][:, 1, :, 0].any(1),
        fired=opened & z["cue"][:, 1, :, 0].any(1),
    ).items():
        m = t & gate
        rows.append(
            dict(
                task="duration",
                scope=name,
                n=m.sum(),
                plants=len(np.unique(z["r"][m])),
                actual=y[m, 1].sum(),
                damage=y[m, 2].sum(),
                active_ray=ray[m].sum(),
                active_hit=hurt[m].sum(),
                release_before_hit=(y[m, 2] & ~hurt[m] & z["released"][m]).sum(),
                holds_1s=(hold[m] > 64).sum(),
                holds_2s=(hold[m] > 128).sum(),
                t_won=d.win.to_numpy()[z["r"][m]].sum(),
            )
        )


def main():
    d = development()[0]
    z = prepare(d)
    unseen = ~z["opened"][:, 0, 0]
    assert unseen[z["onset"]].sum() == 144
    z = {k: v[unseen] for k, v in z.items()}
    y = np.c_[z["ray"].any(1), z["lead"] <= 128]
    p = forecast(d, z, y)
    rows = []
    score(rows, d, z, y, p)
    audit(rows, d, z, y, p)
    paired(rows, d, z, y)
    transfer(rows, d, z)
    sustained(rows, d, z, y)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "tandempeek.csv", index=False, float_format="%.10g")
    print(
        frame[
            frame.scope.isin(["grid", "onset"])
            & frame.task.isin(["direction", "frozen", "actual", "damage", "correct_square", "drift_gap"])
            & frame.ref.isin(["motion", "peek", "room"])
        ][["scope", "task", "model", "ref", "n", "positive", "brier", "base", "gain", "series_low", "series_high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

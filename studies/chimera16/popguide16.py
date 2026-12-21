"""Was someone in position to use a teammate's flash? Development spectators only.

Use the most affected opponent at a unique 5v5 detonation. A new report
above 1.1s follows Leetify's public counting threshold, applied here to
the recorded duration at onset. This is not a calibrated blind interval.

Timing study: hold a torso point fixed at the detonation pose and move
the other four members of the thrower's side through their observed poses.
Count blocked-to-open static rays at adjacent half-second endpoints.
Nearby unaffected opponents at the same instant are a spatial comparison.
They can have different cover. A stricter control pairs a short report
with a long report when both have a clear static eye-to-flash segment.

Forecast study: pick one blocked, ready teammate from pre/current poses.
Test paths from their previous quarter second against reversed and peer
motion. Future rays use both actual poses and approximate smoke. The
forecasts concern a possible sightline, not attention, damage or intent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def dist(v):
    return np.linalg.norm(v, axis=-1)


def body(x, eyes=False):
    out = x[..., :3].copy()
    out[..., 2] += (64 - 18 * x[..., 11]) if eyes else (45 - 14 * x[..., 11])
    return out


def degrees(actor, direction):
    yaw, pitch = np.moveaxis(np.deg2rad(actor[..., 3:5]), -1, 0)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    dot = (direction * forward).sum(-1) / dist(direction).clip(min=1)
    return np.rad2deg(np.arccos(dot.clip(-1, 1)))


def rays(d, eye, target, comparison, weak, moving):
    """Time index 3 is the detonation. Future aiming does not select paths."""
    fixed = np.empty(eye.shape[:-1], bool)
    other = np.empty_like(fixed)
    brief = np.empty_like(fixed)
    actual = np.empty((len(eye), 3, 4), bool)
    trials = np.empty((len(eye), 3, 2, 4), bool)
    for name, rows in d.groupby("map").indices.items():
        path = Path.home() / ".awpy" / "tris" / f"de_{name}.tri"
        tri = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def check(p, q, scene=scene):
            q = np.broadcast_to(q, p.shape)
            return clear(scene, p.reshape(-1, 3), q.reshape(-1, 3)).reshape(p.shape[:-1])

        group = eye[rows]
        point = target[rows, None, None]
        fixed[rows] = check(group, point)
        other[rows] = check(group, comparison[rows, None, None])
        brief[rows] = check(group, weak[rows, None, None])
        actual[rows] = check(group[:, [1, 4, 5]], moving[rows, :, None])
        here = group[:, 3]
        step = here - group[:, 2]
        for h, motion in enumerate((step, -step, np.roll(step, 1, axis=1))):
            later = here[:, None] + np.array([1, 2])[None, :, None, None] * motion[:, None]
            # Both the predicted motion segment and the line to the opponent
            # must be free of static walls. Never extrapolate through one.
            reachable = check(later, here[:, None])
            trials[rows, h] = check(later, point) & reachable & (dist(motion) > 1)[:, None]
        del check, mesh, scene, tri
    return fixed, other, brief, actual, trials


def smoke(d, clock, x, ally, enemy):
    out = np.zeros((len(d), 2, 4), bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            table = dict(f)
        m = d.iloc[ix].copy()
        for h, (k, elapsed) in enumerate([(5, 0.25), (6, 0.5)]):
            m["seconds"] = clock[ix] + elapsed
            cloud = render(m, x[ix, k : k + 1], table)[:, 0]
            out[ix, h] = cloud[np.arange(len(ix))[:, None], ally[ix], enemy[ix, None]]
    return out


def contrast(keys, y, ref):
    """Paired differences, resampling whole series."""
    j = pd.factorize(keys)[0]
    n = np.bincount(j)
    s = np.bincount(j, weights=y.astype(float) - ref.astype(float))
    m = len(n)
    rep = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 5000)
    lo, hi = np.quantile((rep @ s) / (rep @ n), [0.025, 0.975])
    return dict(series=m, rate=y.mean(), baseline=ref.mean(), gain=s.sum() / n.sum(), low=lo, high=hi)


def changes(rays, live):
    # Far pre, pre, post, far post, and narrow windows around the pop.
    a = [0, 1, 3, 5, 2, 3]
    b = [1, 3, 5, 6, 3, 4]
    return ((~rays[:, a]) & rays[:, b] & live[:, a] & live[:, b]).sum(2)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "popgrid-local.npz") as f:
        r, tick, clock, who, x, present = [f[k] for k in ["r", "tick", "clock", "who", "x", "present"]]
        np.testing.assert_array_equal(f["offsets"], [-64, -32, -16, -1, 0, 16, 32, 64, 128])
    opponent = np.arange(10) // 5 != who[:, None] // 5
    fresh = np.where(opponent & (x[:, 3, :, 14] == 0), x[:, 4, :, 14], 0)
    ok = fresh.max(1) > 1.1
    overlap = (np.diff(r) == 0) & (np.diff(tick) <= 64)
    isolated = ~(np.r_[False, overlap] | np.r_[overlap, False])[ok]
    enemy = fresh[ok].argmax(1)
    r, tick, clock, who, x, present, opponent = [v[ok] for v in (r, tick, clock, who, x, present, opponent)]
    ix = np.arange(len(r))
    ally = np.where((~opponent) & (np.arange(10) != who[:, None]))[1].reshape(-1, 4)
    frame = d.iloc[r].reset_index(drop=True)
    snapshots = np.array([0, 1, 2, 4, 5, 6, 7])
    a = x[ix[:, None, None], snapshots[None, :, None], ally[:, None, :]]
    b = x[ix[:, None], snapshots, enemy[:, None]]
    eye = body(a, True)
    target = body(b[:, 3])
    other = body(x[:, 4])
    off = dist(other - target[:, None])
    valid = opponent & (x[:, 3, :, 14] == 0) & (x[:, 4, :, 14] == 0)
    control = np.where(valid, off, np.inf).argmin(1)
    paired = valid.any(1) & (off[ix, control] <= 600)
    with np.load(OUT / "popfield-local.npz") as f:
        np.testing.assert_array_equal((r, tick), (f["r"][ok], f["tick"][ok]))
        flash = f["clear_flash"][ok]
        wall = f["wall"][ok][ix[:, None], ally, enemy[:, None]]
        cloud0 = f["smoke"][ok][ix[:, None], ally, enemy[:, None]]
    mild = (fresh[ok] > 0) & (fresh[ok] <= 1.1) & flash
    near = np.where(mild, off, np.inf).argmin(1)
    matched = mild.any(1) & flash[ix, enemy] & (off[ix, near] <= 600)
    fixed, wrong, brief, actual, trials = rays(
        frame, eye, target, other[ix, control], other[ix, near], body(b[:, [1, 4, 5]])
    )
    assert not (fixed[:, 3] & ~wall).any()
    live = a[..., 5] > 0
    complete = present[:, snapshots].all((1, 2))
    shift = changes(fixed, live)
    elsewhere = changes(wrong, live)
    event = shift > 0
    alt = elsewhere > 0
    short = changes(brief, live) > 0
    # First qualifying flash in each round, regardless of later actions.
    first = np.r_[True, np.diff(r) != 0]
    # At detonation, restrict to allies behind static cover, no positive
    # flash report, loaded and not reloading. Freeze the target for forecasts.
    now = a[:, 3]
    angle = degrees(now, target[:, None] - eye[:, 3])
    distance = dist(target[:, None] - eye[:, 3])
    ready = (~fixed[:, 3]) & (now[..., 14] == 0) & (now[..., 8] > 0) & (now[..., 9] == 0)
    choice = ready & (angle <= 60) & (distance <= 2200) & live[:, 2]
    score = angle + distance / 100
    selected = np.where(choice, score, np.inf).argmin(1)
    flags = trials.any(2) & choice[:, None]
    # Actual endpoint poses are outcomes only. Require the opponent to
    # remain alive. Smoke may be present in a geometrically open lane.
    facing = degrees(a[:, 4:6], body(b[:, 4:6])[:, :, None] - eye[:, 4:6])
    open_pair = actual[:, 1:] & live[:, 4:6] & (b[:, 4:6, None, 5] > 0)
    cloud = smoke(frame, clock, x, ally, enemy)
    active = open_pair & (~cloud) & (facing <= 45) & (a[:, 4:6, :, 14] == 0)
    # Require the pre-window actor to be unflashed immediately before
    # detonation, so the blast itself cannot lower the pre-window rate.
    real_pre = (~actual[:, 0]) & fixed[:, 3] & live[:, 1]
    real_post = (~fixed[:, 3]) & open_pair[:, 1]
    clear_pre = real_pre & ~cloud0 & (angle <= 45) & (x[ix[:, None], 3, ally, 14] == 0)
    clear_post = (~fixed[:, 3]) & active[:, 1]
    # Separate simultaneous openings at +0.5 from a second teammate
    # gaining a line to the same frozen spot by +1. Neither implies a trade.
    initial = ~fixed[:, 3] & fixed[:, 5] & live[:, 5]
    later = ~fixed[:, 5] & fixed[:, 6] & live[:, 5] & live[:, 6]
    sequential = initial.any(1) & later.any(1)
    assert np.array_equal(initial.sum(1), shift[:, 2])
    np.testing.assert_array_equal(np.lexsort((tick, r)), ix)
    outcome = active.any(1)
    calls = flags.any(2)
    which = np.where(flags, score[:, None], np.inf).argmin(2)
    series = frame.series.to_numpy()
    result = []
    for split, pool in [("core", r < n), ("extra", r >= n)]:
        for scope, keep in [
            ("all", complete),
            ("first_pop", complete & first),
            ("isolated", complete & isolated),
            ("throw_t", complete & (who < 5)),
            ("throw_ct", complete & (who >= 5)),
            ("all_alive", complete & (x[:, snapshots][..., 5] > 0).all((1, 2))),
            ("neighbor", complete & paired),
            ("short_report", complete & matched),
        ]:
            mask = pool & keep
            q = event[mask]
            others = short[mask] if scope == "short_report" else alt[mask]
            for name, y, ref in [
                ("post_pre", q[:, 2], q[:, 1]),
                ("post_late", q[:, 2], q[:, 3]),
                ("quarter", q[:, 5], q[:, 4]),
                ("moving", real_post[mask].any(1), real_pre[mask].any(1)),
                ("screened", clear_post[mask].any(1), clear_pre[mask].any(1)),
            ]:
                result.append(
                    dict(
                        split=split,
                        scope=scope,
                        test=name,
                        n=len(q),
                        rounds=np.unique(r[mask]).size,
                        hits=y.sum(),
                        ref_hits=ref.sum(),
                        pre_early=q[:, 0].sum() if name == "post_pre" else np.nan,
                        pre=q[:, 1].sum() if name == "post_late" else ref.sum(),
                        post=y.sum(),
                        late=q[:, 3].sum() if name in ("post_pre", "post_late") else np.nan,
                        multiple=(shift[mask, 2] > 1).sum() if name == "post_pre" else np.nan,
                        second_opens_later=sequential[mask].sum() if name == "post_pre" else np.nan,
                        **contrast(series[mask], y, ref),
                    )
                )
            if scope in ("neighbor", "short_report"):
                dt = q[:, 2].astype(float) - q[:, 1]
                dc = others[:, 2].astype(float) - others[:, 1]
                result.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="vs_neighbor",
                        n=len(q),
                        rounds=np.unique(r[mask]).size,
                        pre=q[:, 1].sum(),
                        post=q[:, 2].sum(),
                        ref_pre=others[:, 1].sum(),
                        ref_post=others[:, 2].sum(),
                        ref_flash_ray=flash[mask, (near if scope == "short_report" else control)[mask]].sum(),
                        **contrast(series[mask], dt, dc),
                    )
                )
        for h, name in enumerate(["forward", "reverse", "peer"]):
            select = which[:, h]
            call = pool & calls[:, h]
            for group, mask in [("alerts", call), ("first", call & ~pd.Series(r).where(call).duplicated().to_numpy())]:
                candidate = select[mask]
                z = ix[mask]
                reached = outcome[z, candidate]
                ref = outcome[z, selected[mask]]
                result.append(
                    dict(
                        split=split,
                        scope=group,
                        test=name,
                        n=len(z),
                        rounds=np.unique(r[z]).size,
                        eligible=(pool & choice.any(1)).sum()
                        if group == "alerts"
                        else np.unique(r[pool & choice.any(1)]).size,
                        hits=reached.sum(),
                        ref_hits=ref.sum(),
                        static=fixed[z, 4:6, candidate].any(1).sum(),
                        open_actual=open_pair[z, :, candidate].any(1).sum(),
                        no_smoke=(open_pair[z, :, candidate] & ~cloud[z, :, candidate]).any(1).sum(),
                        in_view=(open_pair[z, :, candidate] & ~cloud[z, :, candidate] & (facing[z, :, candidate] <= 45))
                        .any(1)
                        .sum(),
                        head_blocked=(~wall[z, candidate]).sum(),
                        head_hits=(~wall[z, candidate] & reached).sum(),
                        quarter=active[z, 0, candidate].sum(),
                        misses=(~reached).sum(),
                        changed=(candidate != selected[mask]).sum(),
                        **contrast(series[mask], reached, ref),
                    )
                )
        for good in [True, False]:
            q = ix[pool & calls[:, 0] & (outcome[ix, which[:, 0]] == good)]
            if len(q):
                i = q[np.argmin(clock[q])]
                k = which[i, 0]
                print(
                    split,
                    good,
                    frame.demo.iloc[i],
                    frame["round"].iloc[i],
                    tick[i],
                    clock[i],
                    "throw,peer,target",
                    who[i],
                    ally[i, k],
                    enemy[i],
                    "report",
                    b[i, 3, 14],
                    "motion",
                    dist(eye[i, 3, k] - eye[i, 2, k]),
                    "distance",
                    distance[i, k],
                    "angle",
                    angle[i, k],
                    "opened",
                    open_pair[i, :, k],
                    "smoke",
                    cloud[i, :, k],
                    "facing",
                    facing[i, :, k],
                    "available",
                    active[i, :, k],
                )
    table = pd.DataFrame(result)
    table.to_csv(OUT / "popguide.csv", index=False, float_format="%.8g")
    print(table.query("scope=='all' or test in ('post_pre','vs_neighbor','forward')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

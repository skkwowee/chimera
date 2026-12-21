"""Development replay audit of flash-centered yaw and subsequent firearm contact.

Fix the detonation bearing at the last pre-event eye position across all
samples. A peak requires a 35-degree increase and decrease in absolute yaw
error either side of the peak. This measures camera motion, not perception
or intent. A reflected bearing keeps each starting error's magnitude. A
teammate control borrows signed motion relative to the same starting pose.
Response tests use only pre-event turns. Post-event returns are labels.
Timing panels exclude previously reported flashes at four sampled ticks
and require survival through +32. Static geometry ignores smoke and props.
Duration models explain a demo field with hindsight knowledge of exact pop
coordinates. They do not recover screen blindness or hearing. Reported
intervals resample series with each player-event equally weighted.
The diff column always subtracts control from actual, so negative favors
actual on Brier scores. A win simply counts actual greater than control.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LAGS = np.array([-64, -32, -16, -1, 0, 16, 32, 64, 128])


def wrap(v):
    return (v + 180) % 360 - 180


def sight(d, r, x, xyz):
    eye = x[:, 3, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, 3, :, 11]
    delta = xyz[:, None] - eye
    los = np.zeros(eye.shape[:2], bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        los[ix] = clear(scene, eye[ix].reshape(-1, 3), np.repeat(xyz[ix], 10, axis=0)).reshape(-1, 10)
        del mesh, scene, tri
    return delta, los


def combat(r, tick):
    events = np.load(OUT / "popfire-local.npz")["events"]
    a, t, i, j, g, k, h = events.T
    shot = (g == 1) & (k == 0) & (h > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    # Lookup the next and previous event for each recipient or attacker.
    fields = {}
    for name, slot in [("in", j), ("out", i)]:
        unit = 10000000
        assert (t.max() < unit - 128) and (tick.min() > 128)
        base = unit * (10 * r[:, None].astype(np.int64) + np.arange(10)) + tick[:, None]
        v = np.sort(unit * (a[shot].astype(np.int64) * 10 + slot[shot]) + t[shot])
        for suffix, start, stop in [("prior", -64, -1), ("early", 1, 32), ("later", 33, 128), ("next", 1, 128)]:
            fields[name + "_" + suffix] = np.searchsorted(v, base + stop + 1) > np.searchsorted(v, base + start)
    return fields


def summarize(d, r, rows, split, group, test, ev, val, ref):
    if not len(ev):
        return
    val, ref = val.astype(float), ref.astype(float)
    sid = pd.factorize(d.series.iloc[r[ev]])[0]
    count = sid.max() + 1
    samples = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=4000)
    ci = np.quantile((samples @ np.bincount(sid, val - ref)) / (samples @ np.bincount(sid)), [0.025, 0.975])
    rows.append(
        dict(
            split=split,
            group=group,
            test=test,
            n=len(ev),
            events=len(np.unique(ev)),
            rounds=len(np.unique(r[ev])),
            series=count,
            actual=val.mean(),
            control=ref.mean(),
            diff=(val - ref).mean(),
            low=ci[0],
            high=ci[1],
            wins=(val > ref).sum(),
            losses=(val < ref).sum(),
        )
    )


def duration_models(d, r, n, rows, valid, enemy, x, dist, elev, angle):
    """Known pop coordinates and -1 eye pose. This is an event explanation.
    Compare predicting reported duration >=1.5 s from earlier facing and
    changed angle using the actual -1 pose or substituted turn trajectories.
    """
    p, q = np.where(valid)
    side = q // 5
    peer = side * 5 + (q + 1) % 5
    az = angle[p, 2, q]
    pitch = x[p, 2, q, 4]
    alt_q = side[:, None] * 5 + (q[:, None] + np.arange(1, 5)) % 5
    options = valid[p[:, None], alt_q]
    nearest = np.where(options, abs(dist[p[:, None], alt_q] - dist[p, q, None]), np.inf).argmin(1)
    peer = np.where(options.any(1), alt_q[np.arange(len(q)), nearest], peer)
    target = x[p, 4, q, 14] >= 1.5
    range_ = dist[p, q]

    def facing(a, b):
        h = np.deg2rad(elev[p, q])
        th = np.deg2rad(b)
        cosine = np.cos(np.deg2rad(a)) * np.cos(th) * np.cos(h) - np.sin(th) * np.sin(h)
        a3 = np.degrees(np.arccos(cosine.clip(-1, 1)))
        return np.c_[a3, np.maximum(a3 - 45, 0), np.maximum(a3 - 90, 0), a3 * range_]

    base = np.c_[side, enemy[p, q], range_, range_**2, elev[p, q], facing(az, pitch)]

    def turned(k, before, after, sign=1):
        turn = sign * (x[p, after, k, 3:5] - x[p, before, k, 3:5])
        return np.c_[base, facing(az + turn[:, 0], pitch + turn[:, 1])]

    models = dict(
        base=base, actual=turned(q, 2, 3), wrong=turned(peer, 2, 3), lag=turned(q, 1, 2), reverse=turned(q, 2, 3, -1)
    )
    present = angle[p, 3, q]
    assert np.allclose(models["actual"][:, -4:], facing(present, x[p, 3, q, 4]), atol=0.05, rtol=1e-4)
    models["current"] = np.c_[base[:, :5], facing(present, x[p, 3, q, 4])]

    def horiz(az):
        angle2 = abs(az)
        return np.c_[angle2, np.maximum(angle2 - 45, 0), np.maximum(angle2 - 90, 0), angle2 * range_]

    models["yaw"] = np.c_[base[:, :5], horiz(az), horiz(present)]
    for split in ("teams", "maps", "extra"):
        held = (r[p] >= n) if split == "extra" else (r[p] < n)
        pred = {k: np.full(len(p), np.nan) for k in models}
        for _, _, train, test in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r[p], train))
            b = np.flatnonzero(np.isin(r[p], test))
            if not len(b):
                continue
            assert set(d.series.iloc[r[p[a]]]).isdisjoint(d.series.iloc[r[p[b]]])
            for name, value in models.items():
                v = StandardScaler().fit(value[a]).transform(value).clip(-7, 7)
                assert np.isnan(pred[name][b]).all()
                pred[name][b] = LogisticRegression(C=0.3).fit(v[a], target[a]).predict_proba(v[b])[:, 1]
        for group, mask in dict(enemy=enemy[p, q], friendly=~enemy[p, q], other_clear=options.any(1)).items():
            ok = held & mask
            for name in ("base", "wrong", "lag", "reverse", "current", "yaw"):
                assert np.isfinite(pred[name][ok] + pred["actual"][ok]).all()
                summarize(
                    d,
                    r,
                    rows,
                    split,
                    group,
                    "long_brier_" + name,
                    p[ok],
                    (pred["actual"][ok] - target[ok]) ** 2,
                    (pred[name][ok] - target[ok]) ** 2,
                )


def study(d, data, n, damage=True):
    r, tick, who, xyz, x = [data[k] for k in ("r", "tick", "who", "xyz", "x")]
    assert (data["offsets"] == LAGS).all()
    assert len(np.unique(np.c_[r, tick], axis=0)) == len(r)
    assert x.shape[:3] == (len(r), len(LAGS), 10)
    assert (x[:, 4, :, 5] > 0).all()
    assert (x[:, 3, :, 5] > 0).all() and (x[:, 3, :, 13] == 0).all()
    delta, los = sight(d, r, x, xyz)
    dist = np.linalg.norm(delta, axis=-1)
    flat = np.linalg.norm(delta[:, :, :2], axis=2)
    bearing = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    yaw = x[..., 3]
    angle = wrap(yaw - bearing[:, None])
    err = abs(angle)
    elev = np.degrees(np.arctan2(delta[:, :, 2], flat))
    side = np.arange(10)[None, :] // 5
    enemy = who[:, None] // 5 != side
    mate = ~enemy & (who[:, None] != np.arange(10))
    clear_before = (x[:, :4, :, 14] == 0).all(1)
    valid = (x[:, :4, :, 5] > 0).all(1) & clear_before & (who[:, None] >= 0) & (flat >= 60) & (abs(elev) <= 50)
    close = valid & (dist <= 1200)
    stable = (x[:, 5:7, :, 5] > 0).all(1)
    prior = err[:, 2] - err[:, 1]
    away = err[:, 3] - err[:, 2]
    back = err[:, 3] - err[:, 5]
    peak = (away >= 35) & (back >= 35)
    start = err[:, 2]
    active = (start <= 75) & (start >= 10)
    early = (err[:, 2] - err[:, 1] >= 35) & (err[:, 2] - err[:, 3] >= 35)
    late = (err[:, 5] - err[:, 3] >= 35) & (err[:, 5] - err[:, 6] >= 35)
    mirror = np.abs(wrap(angle - 2 * angle[:, 2:3]))
    placebo = (mirror[:, 3] - mirror[:, 2] >= 35) & (mirror[:, 3] - mirror[:, 5] >= 35)
    # Measure recovery of original aim separately from approaching the
    # detonation angle. Peaks use roughly quarter-second windows.
    recover = peak & (abs(wrap(yaw[:, 5] - yaw[:, 2])) <= 20)
    recover_late = late & (abs(wrap(yaw[:, 6] - yaw[:, 3])) <= 20)
    # Require no other pop in the preceding/following half second for
    # one descriptive sensitivity. Only other eligible pops are observable.
    isolated = np.ones(len(r), bool)
    order = np.lexsort((tick, r))
    prev, next_ = order[:-1], order[1:]
    near_pop = (r[prev] == r[next_]) & (tick[next_] - tick[prev] <= 32)
    isolated[prev[near_pop]] = False
    isolated[next_[near_pop]] = False
    post = dict(
        pre_angle=start,
        range=dist,
        prior_yaw=prior,
        turn=away,
        flash_duration=x[:, 4, :, 14],
        flash_positive=x[:, 4, :, 14] > 0,
        flash_long=x[:, 4, :, 14] >= 1.5,
        return_16=back,
    )
    if damage:
        post.update(combat(r, tick))
        # Same-tick geometry is a diagnostic only. No outcome or geometry
        # at or after detonation enters the pairing procedure.
        rivals = side[:, None, :] != side[:, :, None]
        with np.load(OUT / "popfield-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(tick, f["tick"])
            clear_ray = rivals & f["wall"] & ~f["smoke"]
            post["incoming_ray"] = clear_ray.any(1)
            post["incoming_aim"] = (clear_ray & (f["angle"] <= 30)).any(1)
        now = x[:, 3, :, :3]
        post["nearest_enemy"] = np.where(rivals, np.linalg.norm(now[:, None] - now[:, :, None], axis=3), np.inf).min(1)
        post["prior_speed"] = 4 * np.linalg.norm(x[:, 2, :, :3] - x[:, 1, :, :3], axis=2)
        post["hp"] = x[:, 3, :, 5]
        post["swing_next"] = post["out_next"].astype(int) - post["in_next"]
        post["swing_prior"] = post["out_prior"].astype(int) - post["in_prior"]
    rows = []
    for split, mask in [("core", r < n), ("extra", r >= n)]:
        groups = dict(
            enemy=close & enemy & los,
            friendly=close & mate & los,
            blocked_enemy=close & enemy & ~los,
            far_enemy=valid & enemy & los & (dist > 1200),
        )
        for name, group in groups.items():
            cohort = group & mask[:, None]

            def report(test, ev, val, ref, split=split, name=name):
                summarize(d, r, rows, split, name, test, ev, val, ref)

            # Timing panels condition on survival across all three windows.
            p, q = np.where(cohort & stable)
            for label, ctrl in [("peak_vs_early", early), ("peak_vs_late", late)]:
                report(label, p, peak[p, q], ctrl[p, q])
            report("recover_vs_late", p, recover[p, q], recover_late[p, q])
            # Equal adjacent 16-tick intervals use the event tick as peak.
            # This uses outcome-clock poses for descriptive timing only.
            peak0 = (err[:, 4] - err[:, 2] >= 35) & (err[:, 4] - err[:, 5] >= 35)
            late0 = (err[:, 5] - err[:, 4] >= 35) & (err[:, 5] - err[:, 6] >= 35)
            report("exact_peak_vs_late", p, peak0[p, q], late0[p, q])
            # Forward postturn displacement depends on whether the player
            # is alive at that future tick. Count a death as no recovery.
            p, q = np.where(cohort & (away >= 35) & (start <= 75))
            for frame in (5, 6, 7):
                live = x[p, frame, q, 5] > 0
                near_original = abs(wrap(yaw[p, frame, q] - yaw[p, 2, q])) <= 20
                near_pop = err[p, frame, q] <= 20
                report(f"recovery_{LAGS[frame]}_vs_facing", p, live & near_original, live & near_pop)
            p, q = np.where(cohort & stable & isolated[:, None])
            report("isolated_peak_vs_late", p, peak[p, q], late[p, q])
            # First qualifying exposure per round. Resolve tied teammates
            # by nearest eye to the flash. A missing future pose or death
            # counts as no observed peak if its required endpoint is absent.
            p, q = np.where(cohort)
            ranked = np.lexsort((q, dist[p, q], tick[p], r[p]))
            first = ranked[np.unique(r[p][ranked], return_index=True)[1]]
            u, v = p[first], q[first]
            report("first_peak_vs_late", u, peak[u, v] & (x[u, 5, v, 5] > 0), late[u, v] & stable[u, v])
            p, q = np.where(cohort & stable & active)
            report("peak_vs_mirror", p, peak[p, q], placebo[p, q])
            report("away_vs_mirror", p, away[p, q] >= 35, mirror[p, 3, q] - mirror[p, 2, q] >= 35)
            p, q = np.where(cohort & active)
            report("all_away_vs_mirror", p, away[p, q] >= 35, mirror[p, 3, q] - mirror[p, 2, q] >= 35)
            if name not in ["enemy", "friendly"]:
                continue
            # Same detonation, same team, nearest in pre-angle, distance and
            # prior turn. Unlike the timing panel no future survival is needed.
            p, q = np.where(cohort & (start <= 75))

            def gap(v, p=p, q=q):
                return abs(v[p] - v[p, q, None])

            if name == "friendly":
                # Compare nonthrower allies to opponents facing the very same
                # detonation. Keep at most one balanced pair per detonation.
                pairs = (
                    groups["enemy"][p]
                    & (start[p] <= 75)
                    & (gap(start) <= 40)
                    & (gap(dist) <= 500)
                    & (gap(elev) <= 30)
                    & (gap(prior) <= 35)
                )
                score = gap(start) / 40 + gap(dist) / 500 + gap(elev) / 30 + gap(prior) / 35
                row, op = np.where(pairs)
                ranking = np.lexsort((score[row, op], p[row]))
                idx = ranking[np.unique(p[row][ranking], return_index=True)[1]]
                a, b, k = p[row[idx]], q[row[idx]], op[idx]
                for field, values in dict(
                    range=dist, angle=start, prior=prior, away=away >= 35, duration=x[:, 4, :, 14]
                ).items():
                    report("enemy_match_" + field, a, values[a, b], values[a, k])
                both = stable[a, b] & stable[a, k]
                a, b, k = a[both], b[both], k[both]
                for field, values in dict(
                    early=early, peak=peak, late=late, net=peak.astype(int) - late, recover=recover
                ).items():
                    report("enemy_match_" + field, a, values[a, b], values[a, k])
            cost = gap(start) / 30 + gap(dist) / 350 + gap(elev) / 20 + gap(prior) / 30
            peers = cohort[p] & (side == q[:, None] // 5) & (np.arange(10) != q[:, None]) & (start[p] <= 75)
            near = peers & (gap(start) <= 30) & (gap(dist) <= 350) & (gap(elev) <= 20) & (gap(prior) <= 30)
            use = near.any(1)
            peer = np.where(near, cost, np.inf).argmin(1)
            a, b, k = p[use], q[use], peer[use]
            own = angle[a, 2, b]
            peer_turn = wrap(yaw[a, 3, k] - yaw[a, 2, k])
            report("away_vs_peer", a, away[a, b] >= 35, abs(wrap(own + peer_turn)) - abs(own) >= 35)
            treated = away[p, q] >= 35
            controls = near & (abs(away[p]) <= 15)
            use = treated & controls.any(1)
            a, b = p[use], q[use]
            k = np.where(controls, cost, np.inf).argmin(1)[use]
            if damage:
                hidden = ~(post["incoming_ray"][a, b] | post["incoming_ray"][a, k])
                for field in ["in_next", "out_next"]:
                    values = post[field]
                    report("hidden_" + field, a[hidden], values[a[hidden], b[hidden]], values[a[hidden], k[hidden]])
            for label, field in post.items():
                ok = (x[a, 5, b, 5] > 0) & (x[a, 5, k, 5] > 0) if label == "return_16" else np.ones(len(a), bool)
                report("pair_" + label, a[ok], field[a[ok], b[ok]], field[a[ok], k[ok]])
    duration_models(d, r, n, rows, close & los & (enemy | mate), enemy, x, dist, elev, angle)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with np.load(OUT / "popgrid-local.npz") as data:
        report = study(development()[0], data, len(load_forecasts()[0]))
    report.to_csv(OUT / "popturn.csv", index=False, float_format="%.7g")
    print(
        report.query("group=='enemy' and test in ('peak_vs_late','pair_flash_duration','pair_in_next','pair_out_next')")
        .round(5)
        .to_string(index=False)
    )

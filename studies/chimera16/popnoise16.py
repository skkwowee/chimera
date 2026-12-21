"""Direction after an enemy step or shot in the first 250 ms after a flash.

Development-only, retrospective. An opposing player with a fresh report
above 1.1 seconds is a potential listener. No claim about audibility or
the duration of actual impairment. The step range is the recorded event
radius in the independent sampled development cache. The firearm range is
a proximity rule. Bearings are frozen at detonation except in distance
comparisons, which interpolate the source and listener at the step tick.

Take the first nearby enemy emission of each kind in ticks 1..16. Choose
the nearer source at a tie. Compare turns over equal 32-tick periods,
recovery of the pre-flash heading, a different enemy at the same flash
and similar listeners with no corresponding nearby emission until 33..48.
Responses use 32 ticks. A one-second sensitivity requires survival.
Visibility uses static wall rays at detonation. No listener receipts or
comms are available. Series intervals condition on the selected matches.

Positive yaw values mean a decrease in absolute horizontal error. Positive
movement is approach along the horizontal source bearing in game units.
In paired rows, move is post-minus-pre approach, late_move is approach
in ticks 16..32 minus 0..16. "wrong" substitutes an enemy with no emission
of the same kind through tick 32. "quiet_peer" excludes both emission types.
For edge rows source and control refer to inside and outside the band
boundary. The pooled matches stay within core or extra. Intervals are
exploratory and unadjusted for multiple comparisons.

Motivation: Türüdü et al., IFOS Istanbul 2026, abstract OP-086. They
measure angular error 200 ms after selected reactions begin. Here the
clock starts at a flash, with no reaction required or inferred.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def wrap(x):
    return (x + 180) % 360 - 180


def norm(x):
    return np.linalg.norm(x, axis=-1)


def sounds(r, tick):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
        assert len(z["done"]) == 83
    n = len(r)
    first = np.full((n, 10, 2), 129, int)
    prior = np.zeros_like(first)
    hits = np.zeros((n, 10), bool)
    for key, ix in pd.Series(r).groupby(r).indices.items():
        a, b = np.searchsorted(log[:, 0], [key, key + 1])
        _, clock, source, victim, gun, kind, amount = log[a:b].T
        assert (np.diff(clock) >= 0).all()
        shot = (kind == 2) & (gun == 1) & (source >= 0)
        step = (kind == 3) & (source >= 0)
        hurt = (kind == 0) & (amount > 0) & (victim >= 0)
        for i in ix:
            lag = clock - tick[i]
            for h, which in enumerate((shot, step)):
                before = which & (lag >= -31) & (lag <= 0)
                np.add.at(prior[i, :, h], source[before], 1)
                after = which & (lag > 0) & (lag <= 128)
                np.minimum.at(first[i, :, h], source[after], lag[after])
            hits[i, victim[hurt & (lag > 0) & (lag <= 32)]] = True
    with np.load(OUT / "popfire-targets-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        np.testing.assert_array_equal(first, z["emit"])
    return first, prior, hits


def timing_pairs(early, late, attrs, blocked, prior, side, rounds, balance=None):
    """Greedy nearest-state pairing within development split and across rounds."""
    # Timing matches use geometry at the blast. Radius matches interpolate
    # player locations at the cue, with a second test locked at detonation.
    left = np.flatnonzero(early)
    right = np.flatnonzero(late)
    scale = np.array([20, 20, 400, 1.5, 100, 100])
    gap = abs(attrs[left, None] - attrs[None, right]) / scale
    ok = (blocked[left, None] == blocked[None, right]) & (prior[left, None] == prior[None, right])
    ok &= (rounds[left, None] != rounds[None, right]) & (side[left, None] == side[None, right])
    ok &= (gap[:, :, :3] <= 1.5).all(2)
    a, b = np.where(ok)
    cost = gap[a, b, :3].sum(1) + 0.3 * gap[a, b, 3:].sum(1)
    if balance is not None:
        extra = abs(balance[left[a]] - balance[right[b]])
        matched = (extra <= 1).all(1)
        a, b, cost = a[matched], b[matched], cost[matched] + extra[matched].sum(1)
    found = []
    used_l = set()
    used_r = set()
    for k in np.argsort(cost, kind="stable"):
        i, j = left[a[k]], right[b[k]]
        if i not in used_l and j not in used_r:
            found.append([i, j])
            used_l.add(i)
            used_r.add(j)
    return np.asarray(found, int).reshape(-1, 2).T


def ci(ga, gb, a, b):
    """Paired series resamples. For cross-series matching keep both margins."""
    ids = pd.factorize(np.r_[ga, gb])[0]
    m = ids.max() + 1
    rep = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 5000)

    def sample(g, val):
        num = rep @ np.bincount(g, weights=val, minlength=m)
        den = rep @ np.bincount(g, minlength=m)
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)

    delta = sample(ids[: len(a)], a) - sample(ids[len(a) :], b)
    return m, *np.nanquantile(delta, [0.025, 0.975])


def recorded_steps(d):
    """Reconstruct exact sampled last step per half second where available."""
    with np.load(OUT / "demosound-local.npz") as z:
        msg = z["events"][:, :, :, 1]
    a = np.arange(len(d))
    root = (
        pd.Series(a)
        .groupby([d.series.to_numpy(), d.demo.to_numpy(), d["round"].to_numpy()])
        .transform("min")
        .to_numpy()
    )
    clock = np.empty(len(d), int)
    for (series, name), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{name}.npz") as z:
            clock[ix] = z["rounds"][d["round"].to_numpy()[ix] - 1, 0] + 64 * d.seconds.to_numpy()[ix]
    i, j, k = np.where(msg[:, :, :, 0] > 0)
    fields = msg[i, j, k]
    assert (fields[:, 2] == 1100).all()
    t = clock[i] - (7 - j) * 32 - fields[:, 1].astype(int)
    key = pd.MultiIndex.from_arrays([root[i], t, k])
    valid = ~key.duplicated()
    return key[valid], fields[valid, 3:]


def radius_check(
    d, n, rounds, seq, series, event, listener, frame, enemy, lag, prior, live, hurt, blocked, result, clock
):
    """Pair blocked step emissions on either side of a distance threshold.

    A conservative 25-unit gap around each boundary absorbs most
    interpolation error in emitter coordinates. The error for the
    listener is unknown. Do not interpret the nominal radius as a
    discontinuity in received audio. Matching is retrospective.
    """
    step = lag[:, :, 1]
    q, k = np.where(enemy & live[:, None] & (step <= 16) & (frame[:, 5, :, 5] > 0) & blocked)
    t = step[q, k]
    l = listener[q]
    s = series[q]
    subj = frame[q, :, l]
    who = frame[q, :, k]
    w = t[:, None] / 16
    src = who[:, 4, :3] + w * (who[:, 5, :3] - who[:, 4, :3])
    obs = subj[:, 4, :3] + w * (subj[:, 5, :3] - subj[:, 4, :3])
    ids, xyz = recorded_steps(d)
    stepkey = pd.MultiIndex.from_arrays([rounds[q], seq[q] + t, k])
    ix = ids.get_indexer(stepkey)
    sampled = ix >= 0
    check = norm(src[sampled] - xyz[ix[sampled]])
    print("sampled locations", len(check), len(q), "approx errors", np.quantile(check, [0.5, 0.95, 0.99]))
    speed = norm(who[:, 4, :3] - who[:, 2, :3]) * 4
    lspeed = norm(subj[:, 4, :3] - subj[:, 2, :3]) * 4
    unannounced = prior[q, k, 1] == 0
    stable = (subj[:, 4, 14] == subj[:, 6, 14]) & (~hurt[q]) & (lag[q, l, 0] > 32)
    other = enemy & (lag[:, :, 1] <= 16)
    other_dist = norm(frame[:, 4, :, :3] - frame[np.arange(len(frame)), 4, listener, None, :3])
    any_close = np.sum(other & (other_dist <= 1100), 1)
    no_other = any_close[q] - (other_dist[q, k] <= 1100) == 0
    tranches = l // 5 + 2 * (rounds[q] >= n)
    by_map = tranches + 4 * pd.factorize(d["map"].to_numpy()[rounds[q]])[0]
    for freeze in [False, True]:
        vec = who[:, 4, :3] - subj[:, 4, :3] if freeze else src - obs
        dist = norm(vec)
        axis = vec[:, :2] / norm(vec[:, :2])[:, None].clip(min=1)
        heading = np.rad2deg(np.arctan2(vec[:, 1], vec[:, 0]))
        pre, start, mid, post = abs(wrap(subj[:, [1, 4, 5, 6], 3] - heading[:, None])).T
        approach = np.diff((subj[:, [0, 1, 4, 5, 6], :2] * axis[:, None]).sum(2), axis=1)
        old, base, early, late = approach.T
        peer_old = ((who[:, 1, :2] - who[:, 4, :2]) * axis).sum(1)
        drift = early + late - base
        attrs = np.column_stack([start, pre, dist, subj[:, 4, 14], speed, lspeed])
        # Extra calipers on prior approach of listener and emitter, phase,
        # and the last quarter second's velocity projected at this bearing.
        recent = ((subj[:, 4, :2] - subj[:, 2, :2]) * axis).sum(1)
        balance = np.column_stack([base / 40, peer_old / 80, clock[event[q]] / 25, recent / 25])
        settings = [("edge", c) for c in (850, 1000, 1100, 1200, 1350)]
        settings += [
            ("edge_quiet", 1100),
            ("edge_sampled", 1100),
            ("edge_tight", 1100),
            ("edge_balanced", 1100),
            ("edge_map", 1100),
        ]
        if freeze:
            settings = [("edge_frozen", 1100), ("edge_frozen_balanced", 1100)]
        for name, cut in settings:
            band = 100 if name == "edge_tight" else 200
            eligible = (abs(dist - cut) >= 25) & (abs(dist - cut) <= band) & (norm(vec[:, :2]) >= 75)
            if name == "edge_quiet":
                eligible &= stable & no_other
            if name == "edge_sampled":
                eligible &= sampled
            if not eligible.any():
                continue
            # One actor per listening opportunity selected by event timing.
            order = np.lexsort((dist, t, q))
            u = order[eligible[order]]
            first = u[np.unique(q[u], return_index=True)[1]]
            use = np.zeros(len(q), bool)
            use[first] = True
            a, b = timing_pairs(
                use & (dist < cut),
                use & (dist > cut),
                attrs,
                np.zeros(len(q), bool),
                unannounced,
                by_map if name == "edge_map" else tranches,
                rounds[q],
                balance if name.endswith("balanced") else None,
            )
            assert (dist[a] < cut).all() and (dist[b] > cut).all()
            assert not (rounds[q[a]] == rounds[q[b]]).any()
            for split, mask in [("core", rounds[q[a]] < n), ("extra", rounds[q[a]] >= n), ("pooled", a >= 0)]:
                i, j = a[mask], b[mask]
                if not len(i):
                    continue
                for metric, v in dict(
                    yaw=start - post,
                    late_yaw=mid - post,
                    net=pre - post,
                    move=drift,
                    start_error=start,
                    pre_move=base,
                    post_move=early + late,
                    pre_accel=base - old,
                    late_move=late - early,
                    early_move=early - 0.5 * base,
                ).items():
                    if cut != 1100 and metric not in ["yaw", "move", "late_move"]:
                        continue
                    if metric == "pre_accel" and not (subj[np.r_[i, j], 0, 5] > 0).all():
                        continue
                    m, lo, hi = ci(s[i], s[j], v[i], v[j])
                    result.append(
                        dict(
                            split=split,
                            sound="step",
                            scope=f"{name}_{cut}",
                            test=metric,
                            n=len(i),
                            rounds=np.unique(rounds[q[i]]).size,
                            pops=np.unique(event[q[i]]).size,
                            series=m,
                            source=v[i].mean(),
                            control=v[j].mean(),
                            gain=(v[i] - v[j]).mean(),
                            low=lo,
                            high=hi,
                            blocked=len(i),
                            median_dist=np.median(dist[i]),
                            control_dist=np.median(dist[j]),
                            median_lag=np.median(t[i]),
                            control_lag=np.median(t[j]),
                            sampled=sampled[i].sum(),
                            sampled_control=sampled[j].sum(),
                            emitter_error50=np.median(check),
                            emitter_error99=np.quantile(check, 0.99),
                        )
                    )


def study(d, n):
    with np.load(OUT / "popgrid-local.npz") as z:
        r, tick, who, x, present, clock = (z[k] for k in ["r", "tick", "who", "x", "present", "clock"])
        np.testing.assert_array_equal(z["offsets"], [-64, -32, -16, -1, 0, 16, 32, 64, 128])
    with np.load(OUT / "popfield-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        wall = z["wall"]
        smoke = z["smoke"]
    first, prior, hurt = sounds(r, tick)
    fresh = (x[:, 3, :, 14] == 0) & (x[:, 4, :, 14] > 1.1)
    affected = (who[:, None] // 5 != np.arange(10) // 5) & fresh
    event, listener = np.where(affected)
    rounds = r[event]
    seq = tick[event]
    series = d.series.to_numpy()[rounds]
    row = np.arange(len(event))
    frame = x[event]
    subject = x[event, :, listener]
    assert subject.shape == (len(event), 9, 15)
    live = (subject[:, [1, 2, 4, 5, 6], 5] > 0).all(1)
    assert present[event[:, None], [1, 2, 4, 5, 6], listener[:, None]][live].all()
    delta = frame[:, 4, :, :3] - subject[:, None, 4, :3]
    distance = norm(delta)
    bearing = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))
    direction = delta[..., :2] / norm(delta[..., :2])[..., None].clip(min=1)
    # Comparing gain on [0,+32] to [-32,0] can reward simply recovering
    # one's original angle. Net compares +32 directly with -32.
    aim = subject[:, [1, 2, 4, 5, 6], 3]
    err = np.abs(wrap(aim[:, :, None] - bearing[:, None, :]))
    pre, _, now, mid, post = np.moveaxis(err, 1, 0)
    one = abs(wrap(subject[:, 7, 3, None] - bearing))
    turned = now - post
    net = pre - post
    movement = (subject[:, 6, :2] - subject[:, 4, :2]) - (subject[:, 4, :2] - subject[:, 1, :2])
    drift = (direction * movement[:, None]).sum(2)
    prev = (direction * (subject[:, 4, :2] - subject[:, 1, :2])[:, None]).sum(2)
    blocked = ~wall[event, listener]
    screened = smoke[event, listener]
    prior_speed = norm(frame[:, 4, :, :3] - frame[:, 2, :, :3]) * 4
    enemy = np.arange(10) // 5 != listener[:, None] // 5
    first = first[event]
    prior = prior[event]
    hurt = hurt[event, listener]
    duration = subject[:, 4, 14]
    yaw_away = abs(wrap(aim[:, 2] - aim[:, 0]))
    result = []
    metrics = dict(
        yaw=turned,
        net=net,
        move=drift,
        pre_gain=pre - now,
        pre_error=pre,
        start_error=now,
        post_error=post,
        early_yaw=now - mid,
        late_yaw=mid - post,
        large=turned >= 15,
        move_before=prev,
        move_after=prev + drift,
    )
    for h, (kind, radius) in enumerate([("gun", 2200), ("step", 1100)]):
        lag = first[:, :, h]
        eligible = enemy & (distance <= radius) & (norm(delta[..., :2]) >= 75)
        src = np.where(eligible, lag + distance / 5000, np.inf).argmin(1)
        age = lag[row, src]
        early = eligible.any(1) & (age <= 16)
        late = eligible.any(1) & (age >= 33) & (age <= 48)
        # A second qualifying blast could reuse an emission for one
        # listener. Keep the last such flash per (round,tick,listener,source).
        repeat = pd.DataFrame(dict(r=rounds, t=seq + age, i=listener, j=src)).duplicated(keep="last").to_numpy()
        raw = early.copy()
        early &= ~repeat
        late &= ~repeat
        keep = early & live
        hid = blocked[row, src]
        no_prev = prior[row, src, h] == 0
        experienced = hurt | (first[row, listener, 0] <= 32)
        nearby_fire_gate = (eligible & (first[:, :, 0] <= 32)).any(1)
        clean = hid & ~experienced & no_prev
        if kind == "step":
            clean &= ~nearby_fire_gate
        attrs = np.column_stack(
            [
                now[row, src],
                pre[row, src],
                distance[row, src],
                duration,
                prior_speed[row, src],
                prior_speed[row, listener],
            ]
        )
        # Wrong source is a different nearby enemy with no emission of
        # this kind for 32 ticks and similar geometry at the same flash.
        da = abs(now - now[row, src, None])
        dd = abs(distance - distance[row, src, None])
        dp = abs(pre - pre[row, src, None])
        alt = eligible & (lag > 32) & (da <= 30) & (dd <= 550) & (blocked == hid[:, None])
        cost = da / 30 + dd / 550 + dp / 30
        peer = np.where(alt, cost, np.inf).argmin(1)
        off = abs(wrap(bearing - bearing[row, src, None]))
        separated = alt & (off >= 20)
        wide = np.where(separated, cost, np.inf).argmin(1)
        silent = alt & (first.min(2) > 32)
        quiet_peer = np.where(silent, cost, np.inf).argmin(1)
        # Inhibition or anti-flash movement before a blast can generate
        # a rebound. Test against a reflection preserving current error.
        mirror = 2 * aim[:, 2] - bearing[row, src]
        phantom = now[row, src] - abs(wrap(aim[:, 4] - mirror))
        for split, pool in [("core", rounds < n), ("extra", rounds >= n), ("pooled", rounds >= 0)]:
            info = dict(
                split=split,
                sound=kind,
                all_early=(raw & pool).sum(),
                dedup=(pool & early).sum(),
                alive=(keep & pool).sum(),
            )

            def record(group, test, i, j, v, w, *, info=info, src=src, age=age, hid=hid):
                if not len(i):
                    return
                a = np.asarray(v, float)
                b = np.asarray(w, float)
                count, low, high = ci(series[i], series[j], a, b)
                result.append(
                    dict(
                        **info,
                        scope=group,
                        test=test,
                        n=len(i),
                        rounds=np.unique(rounds[i]).size,
                        pops=np.unique(event[i]).size,
                        series=count,
                        source=a.mean(),
                        control=b.mean(),
                        gain=(a - b).mean(),
                        low=low,
                        high=high,
                        blocked=hid[i].sum(),
                        screened=screened[i, src[i]].sum(),
                        hurt=hurt[i].sum(),
                        median_lag=np.median(age[i]),
                        median_dist=np.median(distance[i, src[i]]),
                    )
                )

            work = pool & keep
            indices = np.flatnonzero(work)
            order = np.lexsort((listener[indices], distance[indices, src[indices]], seq[indices], rounds[indices]))
            first_idx = indices[order[np.unique(rounds[indices][order], return_index=True)[1]]]
            groups = dict(
                all=indices,
                first=first_idx,
                blocked=np.flatnonzero(work & hid),
                no_contact=np.flatnonzero(work & hid & ~experienced),
                quiet=np.flatnonzero(work & clean),
                steady=np.flatnonzero(work & (yaw_away < 15)),
                away=np.flatnonzero(work & (yaw_away >= 35)),
                strong=np.flatnonzero(work & (duration >= 3) & (subject[:, 6, 14] == duration)),
            )
            for group, i in groups.items():
                j = src[i]
                record(group, "yaw_vs_pre", i, i, turned[i, j], (pre - now)[i, j])
                record(group, "yaw_vs_reset", i, i, turned[i, j], (now - pre)[i, j])
                record(group, "toward_vs_pre", i, i, (prev + drift)[i, j], prev[i, j])
                if group in ("all", "blocked"):
                    record(group, "late_vs_early", i, i, (mid - post)[i, j], (now - mid)[i, j])
                    record(group, "yaw_vs_mirror", i, i, turned[i, j], phantom[i])
            for group, allowed, other in [
                ("wrong", alt, peer),
                ("separated", separated, wide),
                ("quiet_peer", silent, quiet_peer),
            ]:
                i = np.flatnonzero(work & allowed.any(1))
                assert (src[i] != other[i]).all()
                for key in ("yaw", "early_yaw", "late_yaw", "net", "move", "large", "pre_error", "start_error"):
                    val = metrics[key]
                    record(group, key, i, i, val[i, src[i]], val[i, other[i]])
                viable = i[subject[i, 7, 5] > 0]
                val = now - one
                record(group, "one_second", viable, viable, val[viable, src[viable]], val[viable, other[viable]])
                if group == "wrong":
                    # Sensitivity to early recoil or return from an anti-flash turn.
                    # A descriptive subgroup, selected on observed first-quarter yaw.
                    still = i[abs(wrap(aim[i, 3] - aim[i, 2])) <= 10]
                    val = metrics["late_yaw"]
                    record(group, "late_after_still", still, still, val[still, src[still]], val[still, other[still]])
                    locked = i[(duration[i] >= 3) & (subject[i, 6, 14] == duration[i]) & hid[i] & ~experienced[i]]
                    record(
                        group,
                        "long_blocked_yaw",
                        locked,
                        locked,
                        turned[locked, src[locked]],
                        turned[locked, other[locked]],
                    )
                    timed = age[i, None, None] / 16
                    actor = frame[i, 4, :, :3] + timed * (frame[i, 5, :, :3] - frame[i, 4, :, :3])
                    rel = actor - actor[np.arange(len(i)), listener[i], None, :]
                    heading = np.rad2deg(np.arctan2(rel[..., 1], rel[..., 0]))
                    correction = abs(wrap(aim[i, 2, None] - heading)) - abs(wrap(aim[i, 4, None] - heading))
                    live_pair = (frame[i, 5, src[i], 5] > 0) & (frame[i, 5, other[i], 5] > 0)
                    ii = i[live_pair]
                    record(
                        group,
                        "interpolated_yaw",
                        ii,
                        ii,
                        correction[live_pair, src[ii]],
                        correction[live_pair, other[ii]],
                    )
            a, b = timing_pairs(
                work, pool & late & live, attrs, hid, no_prev, listener // 5 + 2 * (rounds >= n), rounds
            )
            assert (age[a] <= 16).all() and (age[b] >= 33).all()
            for key, val in metrics.items():
                record("later_sound", key, a, b, val[a, src[a]], val[b, src[b]])
            if split != "pooled":
                print(
                    split,
                    kind,
                    "eligible, repeats, alive, hidden, time-pairs",
                    (pool & raw).sum(),
                    (pool & raw & repeat).sum(),
                    work.sum(),
                    (work & hid).sum(),
                    len(a),
                )
    radius_check(
        d, n, rounds, seq, series, event, listener, frame, enemy, first, prior, live, hurt, blocked, result, clock
    )
    return pd.DataFrame(result)


if __name__ == "__main__":
    report = study(development()[0], len(load_forecasts()[0]))
    report.to_csv(OUT / "popnoise.csv", index=False, float_format="%.8g")
    print(
        report.query("split=='pooled' and (scope=='all' or test in ('yaw','net','move','late_yaw','one_second'))")[
            ["sound", "scope", "test", "n", "source", "control", "gain", "low", "high"]
        ]
        .round(3)
        .to_string(index=False)
    )

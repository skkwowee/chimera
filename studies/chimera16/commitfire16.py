"""Gunfire and defense at the pressured site, development replays.

Forecast at an ordinary preplant cutoff t with a living carrier and
at least two CTs. In (t-1s,t] require a unique first firearm source.
Exclude that shooter from candidates and require >=2 remaining defenders.
Use the nearest living non-initiator vs the other CTs at the SAME shot.
Close is relative distance, not evidence a shot was heard. T vs CT refers
to who opened this window. Follow shots can come from either team.

At t+2 seconds approach requires 150 units displacement, 150 closer to
the site with higher T access at t, and differential progress of 175
against the alternate site. Apply rotateroute16 jump and fallback rules.
Hold means net displacement <=100, which can include going out and back.
Deaths and ended rounds count as neither. A hold need not be a reaction.
Strict pre-shot poses use the last earlier 8Hz sample. Recent motion,
damage and sight at t can already reflect the shot, so this is a forecast,
not a causal effect. Selection at t also requires survival through t.
Fresh requires 64 preceding ticks of silence. Clean excludes own shots,
injury since the shot, or sampled possible sight in the second. Switch
calls require >=60 units of prior half-second displacement for a hold
or <60 for an approach. Each model makes its own first call per round.
Gain means Brier reduction in score rows, nearest minus others minus
predicted contrast in matched rows and raw contrasts for timing and yaw.
Early means shot age <=16 ticks. Unseen requires the latest half
second still in the pre-shot speed category. This is a coarse proxy.
Brisk movement means 60+ units of displacement per half second. The
hold threshold and switch movement criterion differ in horizon.
Sampled sight uses three half-second poses spanning one second. Yaw reductions
are degrees toward a fixed bearing. Side gaps compare shooter minus
matched alternate, T onset minus CT onset, each shot weighted equally.
Direction compares CT movement along the frozen pre-shot bearing,
in units per half second. Positive means toward the shooter's location.
Intervals resample whole series with predictions fixed and are pointwise.
Core held teams and held maps reuse the same outcomes.
"""

import numpy as np
import pandas as pd
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from pressmove16 import centers
from rotatecall16 import anchors, future
from rotateroute16 import bootstrap, outcome
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def onset(d, r):
    start = np.zeros(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[ix] = bounds[d["round"].to_numpy()[ix] - 1, 0]
    tick = start[r] + 64 * d.seconds.to_numpy(int)[r]
    key = d.groupby(["series", "demo", "round"]).seconds.transform(lambda v: v.index.min()).to_numpy()[r]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    src = np.full(len(r), -1)
    age = src.copy()
    quiet = np.zeros(len(r), bool)
    own = np.zeros((len(r), 10), bool)
    hurt = own.copy()
    fired = np.zeros((len(r), 10), int)
    first_hurt = np.zeros(len(r), bool)
    for l, (k, t) in enumerate(zip(key, tick, strict=True)):
        left, right = np.searchsorted(ev[:, 0], [k, k + 1])
        _, when, i, j, gun, kind, hp = ev[left:right].T
        shot = (kind == 2) & (gun > 0) & (i >= 0)
        idx = np.flatnonzero(shot & (when > t - 64) & (when <= t))
        if not len(idx):
            continue
        first = when[idx[0]]
        who = np.unique(i[idx[when[idx] == first]])
        if len(who) != 1:
            continue
        src[l] = who[0]
        age[l] = t - first
        quiet[l] = not np.any(shot & (when >= first - 64) & (when < first))
        fired[l] = np.bincount(i[idx], minlength=10)
        own[l] = fired[l] > 0
        damage = (kind == 0) & (j >= 0) & (hp > 0) & (when >= first) & (when <= t)
        hurt[l, j[damage]] = True
        first_hurt[l] = np.any(damage & (i == src[l]) & (gun > 0))
    return src, age, quiet, own, hurt, fired, first_hurt


def size(v):
    return np.linalg.norm(v, axis=-1)


def error(a, b):
    return abs((a - b + 180) % 360 - 180)


def turning(last, pose, pre, src, i, j, own):
    # Freeze both positions at the last pre-shot sample, isolating yaw.
    # Compare another player from the shooter's side who did not fire in
    # this second. No later position or heading enters target matching.
    n = np.arange(len(i))
    observer = j + 5
    yaw = pose[i[:, None], (pre[i, None] + [-8, -4, 0, 4]).clip(0, 16), observer[:, None], 3]
    delta = last[i, :, :3] - last[i, observer, None, :3]
    dist = size(delta)
    bearing = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    first = src[i]
    angle = error(bearing, yaw[:, 2, None])
    separation = error(bearing, bearing[n, first, None])
    gap = abs(angle - angle[n, first, None])
    ratio = abs(np.log(dist.clip(min=1) / dist[n, first, None].clip(min=1)))
    eligible = (
        (np.arange(10) // 5 == first[:, None] // 5)
        & (last[i, :, 5] > 0)
        & ~own[i]
        & (np.arange(10) != observer[:, None])
    )
    eligible &= (separation >= 15) & (gap <= 25) & (ratio <= np.log(1.6))
    alt = np.where(eligible, gap / 25 + ratio / np.log(1.6), np.inf).argmin(1)
    focus = error(yaw, bearing[n, first, None])
    placebo = error(yaw, bearing[n, alt, None])
    return focus, placebo, eligible.any(1)


def turn_audit(d, z, test, split, rows):
    e, f = z["enemy"], z["fresh"]
    for side, select in [("enemy", e), ("ally", ~e)]:
        for label, mask in dict(all=test, fresh=f, clean=z["clean"] & f, close=f & z["close"]).items():
            use = select & test & mask & z["matched"] & (z["age"] >= 32)
            if use.sum() < 20:
                continue
            target, control = z["focus"][use], z["placebo"][use]
            stats = bootstrap(d, z["r"][use])
            for metric, fun in dict(
                angle=lambda x: x[:, 2],
                before=lambda x: x[:, 1] - x[:, 2],
                after=lambda x: x[:, 2] - x[:, 3],
                change=lambda x: 2 * x[:, 2] - x[:, 1] - x[:, 3],
                large=lambda x: (x[:, 2] - x[:, 3] >= 15).astype(float),
            ).items():
                a, b = fun(target), fun(control)
                rows.append(
                    dict(
                        kind="turn",
                        task="yaw",
                        scope=side + "_" + label,
                        split=split,
                        model=metric,
                        n=len(a),
                        anchors=len(np.unique(z["r"][use])),
                        rate=a.mean(),
                        other=b.mean(),
                        **stats(a - b),
                    )
                )


def side_contrast(d, z, test, split, rows):
    # Post hoc interaction. Contrast a CT's yaw change toward the firing
    # player vs its matched silent target, T onset minus teammate onset.
    # Equal shots, rebuilding ratios from whole-series draws. The control
    # player only serves retrospective analyses. Matching on present yaw
    # may itself induce reversion, so also compare a prior placebo interval.
    for scope, flag in {"fresh": z["fresh"], "clean": z["fresh"] & z["clean"], "ongoing": ~z["fresh"]}.items():
        take = test & flag & z["matched"] & (z["age"] >= 32)
        r, ids, g = np.unique(z["r"][take], return_index=True, return_inverse=True)
        e = z["enemy"][take][ids]
        assert np.all(z["enemy"][take] == e[g])
        names = pd.factorize(d.series.iloc[r])[0]
        m = names.max() + 1
        draws = np.random.default_rng(1629).multinomial(m, np.ones(m) / m, size=5000)
        values = z["focus"][take] - z["placebo"][take]
        change = -np.diff(values, axis=1)
        for key, v in dict(
            before=change[:, 1],
            after=change[:, 2],
            placebo=change[:, 1] - change[:, 0],
            change=change[:, 2] - change[:, 1],
            clipped=(change[:, 2] - change[:, 1]).clip(-20, 20),
        ).items():
            shot = np.bincount(g, weights=v) / np.bincount(g)

            def boot(mask, obs=shot, n=names, s=draws):
                return (s @ np.bincount(n, weights=obs * mask)) / (s @ np.bincount(n, weights=mask))

            low, high = np.quantile(boot(e) - boot(~e), [0.025, 0.975])
            a, b = shot[e].mean(), shot[~e].mean()
            rows.append(
                dict(
                    split=split,
                    task="yaw",
                    kind="side_gap",
                    scope=scope,
                    model=key,
                    n=len(r),
                    enemy=e.sum(),
                    rate=a,
                    other=b,
                    gain=a - b,
                    low=low,
                    high=high,
                )
            )


def build(d, h):
    all_r = anchors(h)
    with np.load(OUT / "radargrid-local.npz") as g:
        grid, ok, alive = (g[key][all_r] for key in ("dist", "nav", "live"))
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[all_r, -1, :, 0] > 0
    access = np.exp(-grid[:, :, -1, :, 0] / 900) * alive[:, None]
    strength = (access[:, :, :5] * (1 + 1.5 * carrier[:, None, :5])).sum(2)
    site = strength.argmax(1)
    order = np.c_[site, 1 - site]
    num = np.arange(len(all_r))
    dist, nav = [a[num[:, None], order] for a in (grid, ok)]
    counts = np.load(OUT / "fireclock-local.npz")["counts"][all_r]
    fired_ix = np.flatnonzero(counts[:, 2:].sum((1, 2)) > 0)
    args = onset(d, all_r[fired_ix])
    source = args[0]
    candidates = alive[fired_ix, 5:] & (np.arange(5, 10) != source[:, None])
    keep = (source >= 0) & (candidates.sum(1) >= 2)
    np.testing.assert_array_equal(args[5][keep], counts[fired_ix[keep], 2:].sum(1))
    src, age, fresh, own, hurt, shots, hit = [v[keep] for v in args]
    pick = fired_ix[keep]
    r = all_r[pick]
    candidates = candidates[keep]
    route = dist[pick, ..., 0]
    m = np.arange(len(r))
    x = h[r, -1]
    t = site[pick]
    center = centers(d.iloc[r])[m, t]
    pre = 15 - age // 8
    assert ((8 * (16 - pre) > age) & (pre >= 8)).all()
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    last = pose[m, pre]
    assert (last[m, src, 5] > 0).all()
    source_pos = last[m, src, :3]

    def track(delta):
        return pose[m, (pre + delta).clip(0, 16), 5:, :3]

    location = track(0)
    gap = size(source_pos[:, None] - location)
    before = size(location - track(-4))
    earlier = size(track(-4) - track(-8))
    # 0.5s motion after the strictly prior frame. Keep comparisons only
    # if the endpoint and all intervening samples precede or equal t.
    after = size(track(4) - location)
    threat = src < 5
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -3:, 5:, :5]
    ct = x[:, 5:, :3]
    foe = x[:, None, :5, :3]
    sep = size(ct[:, :, None] - foe)
    live = alive[pick]
    near = np.exp(-sep / 800) * live[:, None, :5]
    speed = size(h[r, -3, :5, :3] - x[:, :5, :3])
    pressure = access[pick, t]
    path = np.diff(route[:, :, :, 5:], axis=2)
    stride = size(np.diff(h[r, -5:, 5:, :3], axis=1))
    delta = center[:, None] - ct[:, :, :2]
    face = np.cos(np.arctan2(delta[:, :, 1], delta[:, :, 0]) - np.deg2rad(x[:, 5:, 3]))
    i, j = np.where(candidates)
    slot = j + 5
    p = pick[i]
    peer = np.zeros_like(candidates, int)
    for k, mask in enumerate(candidates):
        z = np.flatnonzero(mask)
        peer[k, z] = np.roll(z, -1)
    wrong = peer[i, j]
    assert (j != wrong).all()
    fresh_i = fresh[i]
    # Nearest assignment and its control measured without later coordinates.
    close = np.where(candidates, gap, np.inf).argmin(1)[i] == j
    kin = np.c_[
        d.seconds.to_numpy()[r[i]],
        live[i, :5].sum(1),
        live[i, 5:].sum(1),
        strength[p].max(1),
        pressure[i, 5:].sum(1),
        route[i, :, -1, slot],
        dist[p, :, -1, slot, 1],
        path[i, :, :, j].clip(-140, 140).reshape(len(i), -1),
        stride[i, :, j],
        face[i, j],
        x[i, slot, 5],
        x[i, slot, 7],
        x[i, slot, 11],
        near[i, j].max(1),
        near[i, j].sum(1),
        (near[i, j] * speed[i]).sum(1),
        (near[i, j] * pressure[i, :5]).sum(1),
        ((sep[i, j] < 1100) & live[i, :5]).sum(1),
        before[i, j],
        earlier[i, j],
    ]
    visual = view.any(3)
    own_contact = own[i, slot] | hurt[i, slot] | visual[i, :, j].any(1)
    prior = counts[p, :2]
    baseline = np.c_[
        kin,
        visual[i, :, j],
        hurt[i, slot],
        own[i, slot],
        shots[i, slot],
        hit[i],
        prior.sum((1, 2)),
        prior[np.arange(len(i)), :, slot].sum(1),
        shots[i, :5].sum(1),
        shots[i, 5:].sum(1),
        age[i],
        fresh_i,
        threat[i],
    ]

    def source_features(k):
        proximity = np.exp(-gap[i, k] / 800)
        c = np.c_[proximity, proximity * threat[i], proximity * fresh_i, proximity * age[i], proximity * hit[i]]
        return c

    actual = source_features(j)
    forms = dict(
        kin=kin, context=baseline, actual=np.c_[baseline, actual], wrong=np.c_[baseline, source_features(wrong)]
    )
    # Any discharge within each second by side, excluding own gun.
    # Use fixed CT and source positions near cutoff and mask dead sources.
    prox = np.exp(-size(ct[:, :, None] - x[:, None, :, :3]) / 800) * live[:, None]
    prox[:, np.arange(5), np.arange(5, 10)] = 0

    def prior_fire(start):
        seq = counts[pick, start : start + 2]
        val = prox * (seq.sum(1) > 0)[:, None]
        out = []
        for side in (slice(0, 5), slice(5, 10)):
            out.extend([val[:, :, side].sum(2), (val[:, :, side] * pressure[:, None, side]).sum(2)])
        return np.stack(out, axis=2)

    old, new = prior_fire(0), prior_fire(2)
    forms["ordered"] = np.c_[forms["actual"], old[i, j], new[i, j]]
    forms["shuffled"] = np.c_[forms["wrong"], old[i, wrong], new[i, wrong]]
    forms["previous"] = np.c_[forms["actual"], old[i, j]]
    forms["latest"] = np.c_[forms["actual"], new[i, j]]
    focus, placebo, matched = turning(last, pose, pre, src, i, j, own)
    # Displacement and angular changes up to cutoff only. Latter use
    # the earlier of t and the sample four frames after the pre-shot pose.
    own_yaw = pose[i[:, None], (pre[i, None] + [-4, 0, 4]).clip(0, 16), slot[:, None], 3]
    state = np.c_[
        baseline,
        after[i, j],
        after[i, j] - before[i, j],
        error(own_yaw[:, 1], own_yaw[:, 0]),
        error(own_yaw[:, 2], own_yaw[:, 1]),
        close,
        close * threat[i],
    ]

    def orientation(f):
        return np.c_[f[:, 2], f[:, 1] - f[:, 2], f[:, 2] - f[:, 3], (f[:, 2] - f[:, 3]) * threat[i]]

    wrong_focus = turning(last, pose, pre, src, i, wrong, own)[0]
    forms["brake"] = state
    forms["angle"] = np.c_[state, focus[:, 2], focus[:, 1] - focus[:, 2]]
    forms["turn"] = np.c_[state, orientation(focus)]
    forms["other_turn"] = np.c_[state, orientation(wrong_focus)]
    # Following two seconds used only to define outcomes.
    y = outcome(d, h, all_r, p, slot, site, dist, nav)[0]
    future_ct = future(d, h, all_r)[p, j]
    survived = future_ct[:, 3] > 0
    movement = size(future_ct[:, :3] - ct[i, j])
    # For a site-independent check compare projections onto the
    # same fixed, pre-shot bearing. Use half-second-equivalent units.
    unit = (source_pos[i] - location[i, j]) / gap[i, j, None].clip(min=1)
    bearing_prior = ((location[i, j] - track(-4)[i, j]) * unit).sum(1)
    bearing_later = ((future_ct[:, :3] - ct[i, j]) * unit).sum(1) / 4
    hold = survived & (movement <= 100)
    assert not (y & hold).any()
    return dict(
        r=r[i],
        j=slot,
        src=src[i],
        age=age[i],
        close=close,
        enemy=threat[i],
        fresh=fresh_i,
        clean=~own_contact,
        motion=before[i, j],
        onset_move=size(ct[i, j] - location[i, j]),
        last_half=stride[i, -1, j],
        earlier=earlier[i, j],
        post=after[i, j],
        far=route[i, 0, -1, slot] >= 600,
        focus=focus,
        placebo=placebo,
        matched=matched,
        bearing_prior=bearing_prior,
        bearing_later=bearing_later,
        distance=movement,
        access=route[i, 0, -1, slot],
        space=route[i, 0, -1, slot] >= 150,
        alive=survived,
        approach=y,
        hold=hold,
        forms=forms,
    )


def summarize(d, z, split, task, pred, rows):
    def panel(mask):
        return mask & np.isfinite(pred["actual"])

    y = z[task].astype(float)
    e = z["enemy"]
    f = z["fresh"]
    c = z["clean"]
    start = z["motion"] >= 60
    at = z["age"] >= 32
    groups = dict(
        all=e | ~e,
        fresh_enemy=f & e,
        fresh_ally=f & ~e,
        moving=start,
        survived=z["alive"],
    )
    for scope, mask in groups.items():
        use = panel(mask)
        r = z["r"][use]
        stats = bootstrap(d, r)
        for key, ref in [
            ("context", "kin"),
            ("actual", "context"),
            ("actual", "wrong"),
            ("actual", "kin"),
            ("ordered", "actual"),
            ("ordered", "shuffled"),
            ("latest", "previous"),
            ("brake", "context"),
            ("turn", "brake"),
            ("turn", "other_turn"),
            ("turn", "angle"),
        ]:
            if scope != "all" and (
                scope not in ("fresh_enemy", "fresh_ally", "moving", "survived")
                or (key, ref) not in (("actual", "context"), ("turn", "angle"), ("context", "kin"))
            ):
                continue
            p = pred[key][use]
            old = pred[ref][use]
            truth = y[use]
            delta = (old - truth) ** 2 - (p - truth) ** 2
            rows.append(
                dict(
                    split=split,
                    task=task,
                    scope=scope,
                    kind="score",
                    model=key,
                    ref=ref,
                    n=len(p),
                    anchors=len(np.unique(r)),
                    rate=truth.mean(),
                    forecast=p.mean(),
                    ece=abs(np.bincount((10 * p).astype(int), weights=truth - p)).sum() / len(p),
                    brier=np.mean((p - truth) ** 2),
                    **stats(delta),
                )
            )
    for side, select in [("enemy", e), ("ally", ~e)]:
        for name, sub in dict(
            all=e | ~e,
            fresh=f,
            clean=c,
            clean_fresh=c & f,
            moving=start,
            moving_fresh=start & f,
            far=z["far"],
            survivors=z["alive"],
            motion=f & at,
        ).items():
            m = panel(select & sub)
            r = z["r"][m]
            ids, group = np.unique(r, return_inverse=True)
            near = z["close"][m]
            a = np.bincount(group, weights=near)
            b = np.bincount(group, weights=~near)
            ok = (a > 0) & (b > 0)
            if ok.sum() < 20:
                continue
            assert (a <= 1).all()

            def pair(x, g=group, v=near, keep=ok, den=b, mask=m):
                return np.bincount(g, weights=x[mask] * v)[keep], np.bincount(g, weights=x[mask] * (~v))[keep] / den[
                    keep
                ]

            diff = bootstrap(d, ids[ok])
            first, rest = pair(y)
            for ref in ("context",):
                pa, pb = pair(pred[ref])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope=side + "_" + name,
                        kind="matched",
                        model="nearest",
                        ref=ref,
                        n=len(first),
                        rate=first.mean(),
                        other=rest.mean(),
                        forecast=pa.mean(),
                        other_pred=pb.mean(),
                        **diff(first - rest - pa + pb),
                    )
                )
            if name == "survivors" and task == "hold" and split != "maps":
                for label, metric in dict(
                    prior=z["bearing_prior"], later=z["bearing_later"], change=z["bearing_later"] - z["bearing_prior"]
                ).items():
                    p, q = pair(metric)
                    rows.append(
                        dict(
                            split=split,
                            task="direction",
                            scope=side,
                            kind="timing",
                            model=label,
                            n=len(p),
                            rate=p.mean(),
                            other=q.mean(),
                            **diff(p - q),
                        )
                    )
            if name == "motion" and task == "hold" and split != "maps":
                # No endpoint after cutoff enters this strict event-time check.
                for label, metric in dict(
                    before=z["motion"],
                    after=z["post"],
                    pretrend=z["motion"] - z["earlier"],
                    brake=z["post"] - z["motion"],
                    acceleration=z["post"] - 2 * z["motion"] + z["earlier"],
                ).items():
                    p, q = pair(metric)
                    rows.append(
                        dict(
                            split=split,
                            task="speed",
                            scope=side,
                            kind="timing",
                            model=label,
                            n=len(p),
                            rate=p.mean(),
                            other=q.mean(),
                            **diff(p - q),
                        )
                    )
    # At each forecast choose only the highest scoring candidate. Count
    # the first threshold crossing per round, letting misses count fully.
    for key in ("kin", "context", "turn"):
        prob = pred[key]
        levels = [0.35, 0.50] if task == "approach" else [0.6, 0.7]
        cuts = [("first_call", v, e | ~e) for v in levels] + [
            ("switch", v, ~start if task == "approach" else start) for v in [0.35, 0.5]
        ]
        change = ~start if task == "approach" else start
        still = (z["last_half"] < 60) if task == "approach" else (z["last_half"] >= 60)
        cuts.extend(
            [
                ("unseen", 0.35, change & still),
                ("unseen", 0.50, change & still),
                ("early", 0.5, z["age"] <= 16),
                ("early_switch", 0.35, change & (z["age"] <= 16)),
                ("fresh_switch", 0.5, change & f),
            ]
        )
        for kind, level, eligible in cuts:
            u = np.flatnonzero(panel((prob >= level) & eligible))
            order = np.lexsort((z["j"][u], -prob[u], z["r"][u]))
            ranked = u[order]
            first = ranked[np.r_[True, np.diff(z["r"][ranked]) != 0]] if len(ranked) else ranked
            frame = d.iloc[z["r"][first]]
            first = first[~frame.duplicated(["series", "demo", "round"]).to_numpy()]
            if not len(first):
                continue
            obs = y[first]
            stats = bootstrap(d, z["r"][first])(obs) if d.series.iloc[z["r"][first]].nunique() >= 2 else {}
            rows.append(
                dict(
                    split=split,
                    task=task,
                    scope=str(level),
                    kind=kind,
                    model=key,
                    n=len(first),
                    rate=obs.mean(),
                    forecast=prob[first].mean(),
                    mistakes=(obs == 0).sum(),
                    dead_or_ended=(~z["alive"][first]).sum(),
                    enemy=e[first].sum(),
                    prior_moving=start[first].sum(),
                    already_changed=(change[first] & ~still[first]).sum(),
                    median_age=np.median(z["age"][first]),
                    low=stats.get("low"),
                    high=stats.get("high"),
                )
            )
            if (
                key == "turn"
                and split != "maps"
                and (
                    (kind in ("switch", "unseen", "early") and level == 0.5)
                    or (kind == "first_call" and level == levels[-1])
                )
            ):
                for result in (1, 0):
                    where = np.flatnonzero((obs == result) & f[first])
                    if len(where):
                        k = first[where[0]]
                        print(
                            "example",
                            kind,
                            split,
                            task,
                            level,
                            result,
                            "r,j,src,age,motion,last_half,onset_move,closest,ct_access,alive,displacement",
                            *[
                                z[t][k]
                                for t in (
                                    "r",
                                    "j",
                                    "src",
                                    "age",
                                    "motion",
                                    "last_half",
                                    "onset_move",
                                    "close",
                                    "access",
                                    "alive",
                                    "distance",
                                )
                            ],
                            "context/turn",
                            pred["context"][k],
                            prob[k],
                        )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    z = build(d, h)
    r = z["r"]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        if split != "maps":
            turn_audit(d, z, test, split, rows)
            side_contrast(d, z, test, split, rows)
        folds = list(sets(d, n, r, split))
        for task in ("approach", "hold"):
            y = z[task]
            pred = {key: np.full(len(r), np.nan) for key in z["forms"]}
            for a, b in folds:
                if task == "approach":
                    assert not y[~z["space"]].any()
                    for v in pred.values():
                        v[b & ~z["space"]] = 0
                    a, b = a & z["space"], b & z["space"]
                for key, x in z["forms"].items():
                    sc = StandardScaler()
                    fit = LogisticRegression(C=0.012, max_iter=100)
                    fit.fit(sc.fit_transform(x[a]).clip(-6, 6), y[a])
                    assert np.isnan(pred[key][b]).all()
                    pred[key][b] = fit.predict_proba(sc.transform(x[b]).clip(-6, 6))[:, 1]
            assert all(np.array_equal(np.isfinite(v), test) for v in pred.values())
            summarize(d, z, split, task, pred, rows)
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "commitfire.csv", index=False, float_format="%.9g")
    print(
        report.query("kind=='score' and scope=='all'")[
            ["split", "task", "model", "ref", "n", "rate", "forecast", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

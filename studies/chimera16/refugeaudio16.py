"""Counterfire after a postplant burst opening or a footstep in development.

There are no bullet_impact reports in the impactprobe audit. A probable
near miss here is strictly a direction proxy, never an observed trajectory.
Pick each discharge after 32 quiet ticks by that emitter. Also use the
first player_sound step after neither step nor shot by that actor for
32 ticks. A competitor must be alive just before the cue. Aim uses the
previous tick, frozen victim bearing, and a nominal eye-to-torso line.
Check static wall rays and estimated smoke. This does not model recoil,
spread, flash, actual hearing, perception or intent. A return discharge
can target someone else. Distinguish it from an actual return hit.

The clear miss group requires no positive same-tick firearm damage by
the source, no listener HP loss on that tick, a sampled static line to
head or torso outside the smoke proxy, angle <=8 degrees and projected
error <=64 units. Use 100..1100 units in comparisons. The 1100 threshold
is nominal for footsteps. Both live after the cue, listener silent from
-32 through the cue with no preceding HP loss in those 32 ticks. Actual
hits thus condition on surviving the initial hit. Overlap weights use
regularized logistic group propensity from geometry and pre-cue history.
The motion subset requires a surviving listener at +16. Compare 16-tick
changes around the cue and the preceding change as a timing control.

At +8 retain cone OR clear pairs with both live, no listener shot or
further HP loss. Damage ('deal') means positive firearm damage to this
same emitter by +96, 'delayed' requires first such damage in +40..96.
'Aligned' means the first discharge through +64 is within 15 degrees
of the living emitter and precedes further personal harm. The +8 baseline
updates wall/smoke, emitter alignment and distance. Revised adds listener
motion and aim. The wrong recipient is a cyclic living opponent of the
emitter, or the same listener if alone. Strict fits hold out both teams,
event and map. Intervals resample development series with fits and
weights fixed. Positive forecast gain means lower Brier. Calls use the
first crossing per round, selecting the highest probability on ties.
Call score is precision. Half counts correct calls with >=32 ticks lead.
Repeated burst and step clocks are correlated. No round outcome is used.

"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from fuseclock16 import rounds
from history16 import OUT, development
from recoverfield16 import rays

FILE = OUT / "refugeaudio-local.npz"
AGES = np.array([-65, -33, -17, -1, 0, 8, 16, 32, 64])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angles(src, dst):
    # Use the smaller head or torso angle. Each candidate is a point.
    theta, phi = np.deg2rad(src[:, 5:7]).T
    forward = np.c_[np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), -np.sin(phi)]
    diff = dst[:, 2:5] - src[:, 2:5]
    diff[:, 2] -= 64 - 18 * src[:, 7]
    cos = []
    for offset in [45 - 14 * dst[:, 7], 64 - 18 * dst[:, 7]]:
        v = diff.copy()
        v[:, 2] += offset
        cos.append((forward * v).sum(1) / norm(v).clip(min=1))
    return np.rad2deg(np.arccos(np.maximum(*cos).clip(-1, 1)))


def build(d):
    with np.load(OUT / "fusekit-local.npz") as f:
        plant = dict(zip(f["r"], f["clock"], strict=True))
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        log = f["events"]
    groups = []
    for rid, _start, _bomb, x, e in rounds(d):
        n = len(x)
        if n < 66:
            continue
        for hole in np.flatnonzero((x == 0).all((1, 2))):
            assert hole > 0
            x[hole] = x[hole - 1]
        shot = e[:, :, 4]
        step = e[:, :, 6]
        hurt = np.zeros((n, 10, 10), bool)
        ev = log[log[:, 0] == rid]
        _, tick, src, dst, gun, death = ev.T
        ok = (gun == 1) & (death == 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        hurt[tick[ok], src[ok], dst[ok]] = True
        harm = x[:, :, 0] < np.roll(x[:, :, 0], 1, axis=0)

        def trailing(a, n=n):
            c = np.vstack([np.zeros(10, int), a.cumsum(0)])
            return c[65:n] - c[33 : n - 32]

        fresh = trailing(shot) == 0
        pulse = fresh & (shot[65:] | (step[65:] & (trailing(step) == 0)))
        t, source = np.where(pulse)
        if not len(t):
            continue
        t = t + 65
        live = x[t - 1, :, 0] > 0
        a, j = np.where(live & live[np.arange(len(t)), source, None] & (source[:, None] // 5 != np.arange(10) // 5))
        if not len(a):
            continue
        at = t[a]
        i = source[a]

        def delay(flag, slot, at=at, n=n):
            tick = at[:, None] + np.arange(1, 97)
            period = (tick < n) & flag[tick.clip(max=n - 1), slot[:, None]]
            return np.where(period.any(1), period.argmax(1) + 1, 999)

        def direct(u, v, at=at, n=n, hurt=hurt):
            tick = at[:, None] + np.arange(1, 97)
            period = (tick < n) & hurt[tick.clip(max=n - 1), u[:, None], v[:, None]]
            return np.where(period.any(1), period.argmax(1) + 1, 999)

        fire = delay(shot, j)
        first = np.minimum(at + fire, n - 1)
        prior = at[:, None] + np.arange(-64, 1)
        sampled = (at[:, None] + AGES).clip(max=n - 1)
        target = x[sampled, j[:, None]]
        shooter = x[sampled, i[:, None]]
        groups.append(
            dict(
                r=np.full(len(a), rid),
                age=at,
                i=i,
                j=j,
                gun=shot[at, i],
                end=n - 1 - at,
                fired=fire,
                loss=delay(harm, j),
                again=delay(shot, i),
                received=direct(i, j),
                reply=direct(j, i),
                nearfire=angles(x[first - 1, j], x[first - 1, i]),
                alivefire=x[first - 1, i, 0] > 0,
                hurt=hurt[at, i, j],
                anyhit=hurt[at, i].any(1),
                same=harm[at, j],
                prior=shot[prior, j[:, None]],
                damage=harm[prior, j[:, None]],
                steps=step[prior, j[:, None]],
                priorstep=step[prior, i[:, None]],
                shooter=shooter,
                target9=x[at - 9, j],
                shooter9=x[at - 9, i],
                target=target,
                pre=x[at[:, None] - np.array([1, 9, 17, 33])],
                clock=plant[rid] + (at - 1) / 64,
            )
        )
    z = {k: np.concatenate([a[k] for a in groups]) for k in groups[0]}
    # Trace once per distinct round tick.
    _, ix, rev = np.unique(np.c_[z["r"], z["age"]], axis=0, return_index=True, return_inverse=True)
    pre = z.pop("pre")[ix]
    u, i, j = rev.ravel(), z["i"], z["j"]
    frame = d.iloc[z["r"][ix]].reset_index(drop=True)
    for k, lag in enumerate([1, 9, 17, 33]):
        raw = pre[:, k]
        pose = np.zeros((*raw.shape[:2], 12), "f")
        pose[:, :, :5] = raw[:, :, 2:7]
        pose[:, :, 5] = raw[:, :, 0]
        pose[:, :, 11] = raw[:, :, 7]
        clear, smoke = rays(frame, pose, z["clock"][ix] - (lag - 1) / 64)
        z[f"history{lag}"] = clear[u, j, i] & ~smoke[u, j, i]
        if k == 0:
            z["clear"] = clear[u, i, j] & ~smoke[u, i, j]
            z["reverse"] = z["history1"]
            z["smoke"] = smoke[u, i, j]
    np.savez(FILE, **z)
    return z


def load(d):
    if not FILE.exists():
        return build(d)
    with np.load(FILE) as f:
        if "history9" in f.files:
            return dict(f)
    return build(d)


def geometry(z):
    a = z["shooter"]
    b = z["target"]
    x = a[:, 3]
    y = b[:, 3]
    delta = x[:, 2:5] - y[:, 2:5]
    dist = norm(delta)
    aim = angles(x, y)
    face = angles(y, x)
    source = z["gun"]
    valid = (dist >= 100) & (dist <= 1600)
    cone = (aim <= 8) & (dist * np.sin(np.deg2rad(aim)) <= 64)
    # Require no damage to any opponent on that discharge tick for a miss.
    missed = source & ~z["anyhit"] & ~z["same"]
    prior = ~(z["prior"][:, -33:].any(1) | z["damage"][:, -33:-1].any(1))
    keep = valid & prior & (x[:, 0] > 0) & (y[:, 0] > 0) & (a[:, 4, 0] > 0) & (b[:, 4, 0] > 0)
    clear = z["clear"]
    step = ~source & ~z["same"]
    v = delta[:, :2] / norm(delta[:, :2])[:, None].clip(min=1)

    def movement(u, w, vec):
        def angle(q):
            yaw = np.deg2rad(q[:, 5])
            cos = (np.c_[np.cos(yaw), np.sin(yaw)] * vec).sum(1)
            return np.rad2deg(np.arccos(cos.clip(-1, 1)))

        travel = w[:, 2:4] - u[:, 2:4]
        lateral = np.abs(travel[:, 0] * vec[:, 1] - travel[:, 1] * vec[:, 0])
        return np.c_[angle(u) - angle(w), (travel * vec).sum(1), lateral, norm(travel)]

    prev = movement(b[:, 1], b[:, 2], v)
    before = movement(b[:, 2], y, v)
    earlier = movement(a[:, 2], x, -v)
    after = movement(b[:, 4], b[:, 6], v)
    current = movement(b[:, 4], b[:, 5], v)
    s = movement(a[:, 4], a[:, 6], -v)
    h1 = movement(b[:, 1], y, v)
    h0 = movement(b[:, 0], b[:, 1], v)
    h2 = movement(b[:, 4], b[:, 7], v)
    eligible = keep & (missed | step | z["hurt"])
    groups = dict(
        miss=missed & cone & clear,
        hit=z["hurt"] & cone & clear,
        off=missed & ~cone & clear,
        step=step & cone & clear,
        step_off=step & ~cone & clear,
        blocked=missed & cone & ~clear,
        blocked_step=step & cone & ~clear,
        outside=missed & ~cone & ~clear,
        outside_step=step & ~cone & ~clear,
    )
    return dict(
        eligible=eligible,
        groups=groups,
        dist=dist,
        aim=aim,
        face=face,
        clear=clear,
        cone=cone,
        prev=prev,
        before=before,
        prior8=movement(z["target9"], y, v),
        after=after,
        earlier=earlier,
        current=current,
        other=s,
        h0=h0,
        h1=h1,
        h2=h2,
    )


def conditions(z, m):
    fire = z["fired"]
    safe = z["loss"]
    aligned = (fire <= 64) & (fire < safe) & (z["nearfire"] <= 15) & z["alivefire"]
    reply = z["reply"] <= 96
    outcomes = dict(
        fire8=fire <= 8,
        fire16=fire <= 16,
        fire32=fire <= 32,
        fire64=fire <= 64,
        aligned=aligned,
        injured=safe <= 32,
        deal=reply,
        first=reply & (z["reply"] < z["received"]),
        repeated=z["again"] <= 16,
    )
    # The 125ms checkpoint deliberately separates discharges very
    # close to the cue from later ones. It is not a human response bound.
    risk = (
        m["eligible"]
        & (fire > 8)
        & (safe > 8)
        & (z["end"] > 8)
        & (z["shooter"][:, 5, 0] > 0)
        & (z["target"][:, 5, 0] > 0)
    )
    # Movement analysis is explicitly conditional on measurable poses.
    moving = m["eligible"] & (z["end"] >= 16) & (z["target"][:, 6, 0] > 0)
    changes = {}
    for idx, name in enumerate(["turn", "advance", "lateral", "speed"]):
        changes[name] = m["after"][:, idx] - m["before"][:, idx]
        changes[name + "_pre"] = m["before"][:, idx] - m["prev"][:, idx]
    return dict(
        cue=(m["eligible"], outcomes),
        at8=(risk, {k: outcomes[k] for k in ("fire32", "fire64", "aligned", "deal", "first", "injured")}),
        motion=(moving, changes),
    )


def preconditions(z, m):
    a, b = z["shooter"], z["target"]

    def cues(u, v):
        ang = angles(u, v)
        return np.c_[np.exp(-ang / 20), np.exp(-ang / 5), ang < 55]

    def move(y):
        return np.c_[y[:, 0] / 30, y[:, 1:] / 60]

    place = np.c_[
        z["age"] / 1280,
        z["j"] < 5,
        a[:, 3, 0] / 100,
        b[:, 3, 0] / 100,
        m["dist"] / 900,
        np.exp(-m["dist"] / 500),
        m["clear"],
        z["smoke"],
        z["reverse"],
        cues(b[:, 3], a[:, 3]),
        z["steps"][:, -33:-1].any(1),
        z["prior"][:, :32].any(1),
        z["damage"][:, :32].any(1),
    ]
    hist = np.c_[
        z["history9"],
        z["history17"],
        z["history33"],
        cues(z["target9"], z["shooter9"]),
        cues(b[:, 2], a[:, 2]),
        move(m["prev"]),
        move(m["before"]),
        move(m["earlier"]),
    ]
    angle = cues(a[:, 3], b[:, 3])
    source = np.c_[angle, m["cone"], cues(z["shooter9"], z["target9"])]
    action = np.c_[z["gun"], z["hurt"], z["gun"] * m["clear"], m["cone"] * z["gun"], z["priorstep"][:, -33:-1].any(1)]
    return place, hist, source, action


def fit(x, y, strength=0.35):
    from sklearn.linear_model import LogisticRegression

    reg = LogisticRegression(C=strength, solver="newton-cholesky", max_iter=80, tol=1e-6)
    reg.fit(x, y)
    assert reg.n_iter_.max() < 80
    return reg


def interval(codes, values, w1, w0=None):
    n = codes.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=3000)

    def estimate(w):
        mass = np.bincount(codes, w, minlength=n)
        value = np.zeros((n, values.shape[1]))
        np.add.at(value, codes, w[:, None] * values)
        return (boot @ value) / (boot @ mass).clip(min=1e-9)[:, None]

    dif = estimate(w1)
    if w0 is not None:
        dif -= estimate(w0)
    return np.quantile(dif, [0.025, 0.975], axis=0)


def contrasts(d, z, m, states, pre, rows):
    place, hist, angle, _ = pre
    groups = m["groups"]
    series = d.series.to_numpy()[z["r"]]
    for name, ref in [
        ("miss", "step"),
        ("miss", "off"),
        ("miss", "hit"),
        ("blocked", "blocked_step"),
        ("outside", "outside_step"),
    ]:
        for scope, (allowed, bank) in states.items():
            # Common maximum distance, including for the step controls.
            ix = np.flatnonzero(allowed & (groups[name] | groups[ref]) & (m["dist"] <= 1100))
            y = groups[name][ix]
            if min(y.sum(), (~y).sum()) < 35:
                continue
            assert not (groups[name][ix] & groups[ref][ix]).any()
            # Overlap weights use only group membership and pre-cue state.
            # For off-angle comparisons exclude the defining angle.
            x = np.c_[place[ix], hist[ix]]
            if ref != "off":
                x = np.c_[x, angle[ix]]
            codes = pd.factorize(series[ix])[0]
            values = np.column_stack([v[ix] for v in bank.values()]).astype(float)
            scaled = ((x - x.mean(0)) / x.std(0).clip(min=0.05)).astype(float)
            prop = fit(scaled, y, 5).predict_proba(scaled)[:, 1]
            for method, w in [("raw", np.ones(len(y))), ("overlap", np.where(y, 1 - prop, prop))]:
                left = w * y
                right = w * ~y
                left /= left.sum()
                right /= right.sum()
                ea = 1 / (left @ left)
                eb = 1 / (right @ right)
                smd = (left @ x - right @ x) / x.std(0).clip(min=0.05)
                v1 = left @ values
                v0 = right @ values
                lo, hi = interval(codes, values, left, right)
                for i, outcome in enumerate(bank):
                    rows.append(
                        dict(
                            task=scope,
                            group=name,
                            ref=ref,
                            method=method,
                            outcome=outcome,
                            n=y.sum(),
                            other=(~y).sum(),
                            eff=ea,
                            ref_eff=eb,
                            smd=np.max(np.abs(smd)),
                            score=v1[i],
                            base=v0[i],
                            gain=v1[i] - v0[i],
                            low=lo[i],
                            high=hi[i],
                            series=codes.max() + 1,
                        )
                    )


def peer(z):
    # Keep the actor and event fixed. Move listener features to the
    # next living opponent at the +8 checkpoint. Sole listeners copy self.
    k = np.arange(len(z["r"]))
    order = np.lexsort((z["j"], z["i"], z["age"], z["r"]))
    order = order[(z["end"][order] > 8) & (z["target"][order, 5, 0] > 0)]
    keys = np.stack([z[x][order] for x in ("r", "age", "i")], 1)
    ends = np.r_[np.any(keys[:-1] != keys[1:], 1), True]
    nxt = np.roll(order, -1)
    nxt[ends] = order[np.r_[True, ends[:-1]]]
    k[order] = nxt
    return k


def refresh(d, z, sel):
    # Trace at the forecast checkpoint using only the two live actors.
    if "updated" in z:
        np.testing.assert_array_equal(z["selected"], sel)
        return z["updated"]
    pose = np.zeros((len(sel), 10, 12), "f")
    i = z["i"][sel]
    j = z["j"][sel]
    ix = np.arange(len(sel))
    for who, slot in [("shooter", i), ("target", j)]:
        player = z[who][sel, 5]
        pose[ix, slot, :5] = player[:, 2:7]
        pose[ix, slot, 5] = player[:, 0]
        pose[ix, slot, 11] = player[:, 7]
    frame = d.iloc[z["r"][sel]].reset_index(drop=True)
    wall, smoke = rays(frame, pose, z["clock"][sel] + 9 / 64)
    visible = wall & ~smoke
    values = np.zeros((len(z["r"]), 3), "f")
    values[sel] = np.c_[visible[ix, i, j], visible[ix, j, i], smoke[ix, j, i]]
    np.savez(FILE, **z, selected=sel, updated=values)
    return values


def fits(d, z, m, states, pre, rows):
    place, hist, angle, action = pre
    at8, _ = states["at8"]
    sel = np.flatnonzero(at8 & (m["dist"] <= 1100) & (m["cone"] | m["clear"]))
    r = z["r"][sel]
    # No outcome through the new checkpoint may count as a future reply.
    assert (z["reply"][sel] > 8).all()
    b = z["target"]
    a = z["shooter"]
    initial = np.c_[place, angle]
    start = np.c_[initial, hist]
    active = np.c_[start, action, a[:, 4, 0] / 100, b[:, 4, 0] / 100, z["again"] <= 8]

    def features(v):
        return np.c_[v[:, 0] / 25, v[:, 1:] / 30]

    def facing(x, y):
        ang = angles(x, y)
        return np.c_[np.exp(-ang / 20), np.exp(-ang / 5), ang < 45]

    now = np.c_[active, features(m["current"]), facing(b[:, 5], a[:, 5])]
    look = np.c_[features(m["current"]), facing(b[:, 5], a[:, 5])]
    earlier = np.c_[features(m["prior8"]), facing(b[:, 3], a[:, 3])]
    other = peer(z)
    updates = np.c_[
        features(m["current"]),
        facing(b[:, 5], a[:, 5]),
        facing(a[:, 5], b[:, 5]),
        norm(a[:, 5, 2:5] - b[:, 5, 2:5]) / 900,
    ]
    fresh = refresh(d, z, sel)
    baseline = np.c_[active, updates[:, -4:], fresh]
    current = facing(b[:, 5], a[:, 5])
    now_pose = np.c_[baseline, current]
    current_motion = features(m["current"])
    revised = np.c_[now_pose, current_motion]
    designs = dict(
        baseline=baseline,
        now_pose=now_pose,
        motion=np.c_[baseline, current_motion],
        revised=revised,
        reassigned=np.c_[baseline, look[other]],
        prior=np.c_[baseline, earlier],
        oldmotion=np.c_[now_pose, features(m["prior8"])],
        state=initial,
        history=start,
        active=active,
        after=now,
        old=np.c_[active, earlier],
        wrong=np.c_[active, look[other]],
        joint=np.c_[active, updates],
    )
    folds = list(partners(d, r, 0, "both", True))
    assert (sum(b.astype(int) for a, b in folds) == 1).all()
    miss = m["groups"]["miss"][sel]
    # Candidate first event per round. No alert threshold in this score.
    order = np.lexsort((z["j"][sel], z["i"][sel], z["age"][sel], r))
    first = np.zeros(len(r), bool)
    first[order[np.unique(r[order], return_index=True)[1]]] = True
    for target in ["aligned", "deal", "delayed"]:
        y = (z["reply"][sel] >= 40) & (z["reply"][sel] <= 96) if target == "delayed" else states["at8"][1][target][sel]
        preds = {}
        for name, x in designs.items():
            v = x[sel].astype(float)
            prob = np.empty(len(sel))
            for train, test in folds:
                prob[test] = fit(v[train], y[train]).predict_proba(v[test])[:, 1]
            preds[name] = prob
        for group, keep in dict(
            all=r >= 0,
            miss=miss,
            hit=m["groups"]["hit"][sel],
            step=m["groups"]["step"][sel],
            blocked=m["groups"]["blocked"][sel],
            multiple=sel != other[sel],
            first=first,
            unaligned=m["face"][sel] > 15,
        ).items():
            use = np.flatnonzero(keep)
            if len(use) < 50:
                continue
            codes = pd.factorize(d.series.to_numpy()[r[use]])[0]
            for name, ref in [
                ("history", "state"),
                ("active", "history"),
                ("after", "active"),
                ("after", "wrong"),
                ("after", "old"),
                ("joint", "after"),
                ("baseline", "active"),
                ("now_pose", "baseline"),
                ("motion", "baseline"),
                ("revised", "baseline"),
                ("revised", "reassigned"),
                ("revised", "prior"),
                ("revised", "now_pose"),
                ("revised", "oldmotion"),
                ("revised", "motion"),
            ]:
                score = (preds[name][use] - y[use]) ** 2
                base = (preds[ref][use] - y[use]) ** 2
                lo, hi = interval(codes, (base - score)[:, None], np.ones(len(use)))
                rows.append(
                    dict(
                        task="forecast",
                        group=group,
                        ref=ref,
                        method=name,
                        outcome=target,
                        n=len(use),
                        score=score.mean(),
                        base=base.mean(),
                        gain=(base - score).mean(),
                        low=lo[0],
                        high=hi[0],
                        series=codes.max() + 1,
                        actual=y[use].mean(),
                        estimate=preds[name][use].mean(),
                    )
                )
        for method in ["baseline", "joint", "revised"]:
            p = preds[method]
            for scope, q in dict(all=miss | m["groups"]["blocked"][sel], clear=miss).items():
                for cut in [0.10, 0.15] if target == "delayed" else [0.35, 0.50]:
                    ok = np.flatnonzero(q & (p >= cut))
                    order = ok[np.lexsort((-p[ok], z["age"][sel[ok]], r[ok]))]
                    use = order[np.unique(r[order], return_index=True)[1]]
                    if len(use) < 15:
                        continue
                    codes = pd.factorize(d.series.to_numpy()[r[use]])[0]
                    lo, hi = interval(codes, y[use, None], np.ones(len(use)))
                    lead = z["fired" if target == "aligned" else "reply"][sel[use]] - 8
                    hit = y[use]
                    rows.append(
                        dict(
                            task="call",
                            group=scope,
                            method=method,
                            base=preds["baseline"][use].mean(),
                            outcome=target,
                            n=len(use),
                            cut=cut,
                            score=hit.mean(),
                            estimate=p[use].mean(),
                            low=lo[0],
                            high=hi[0],
                            series=codes.max() + 1,
                            correct=hit.sum(),
                            half=(hit & (lead >= 32)).sum(),
                            median=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                        )
                    )
                    if method == "revised" and scope == "clear" and cut == 0.35 and target == "deal":
                        for flag in [hit & (lead >= 32), ~hit]:
                            for k in use[flag][:1]:
                                u = sel[k]
                                print(
                                    "example",
                                    u,
                                    (z["age"][u] + 8) / 64,
                                    z["i"][u],
                                    z["j"][u],
                                    m["dist"][u],
                                    m["aim"][u],
                                    m["face"][u],
                                    m["current"][u],
                                    p[k],
                                    z["fired"][u],
                                    z["reply"][u],
                                    z["loss"][u],
                                )


def main():
    d = development()[0]
    z = load(d)
    m = geometry(z)
    rows = []
    for group, flag in m["groups"].items():
        ix = flag & m["eligible"] & (m["dist"] <= 1100)
        rows.append(
            dict(
                task="history",
                group=group,
                n=ix.sum(),
                rounds=len(np.unique(z["r"][ix])),
                clear9=z["history9"][ix].mean(),
                clear17=z["history17"][ix].mean(),
                clear33=z["history33"][ix].mean(),
                aimed=(m["face"][ix] <= 10).mean(),
                mean_distance=m["dist"][ix].mean(),
            )
        )
    states = conditions(z, m)
    pre = preconditions(z, m)
    contrasts(d, z, m, states, pre, rows)
    fits(d, z, m, states, pre, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "refugeaudio.csv", index=False, float_format="%.9f")
    print(
        table.query("task=='forecast' and group=='all' and outcome=='deal'")[
            ["method", "ref", "n", "score", "base", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

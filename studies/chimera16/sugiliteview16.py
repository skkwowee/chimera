"""Sugilite. Will the back CT arrive with the front CT still in position?

Use Kalmia development postplant pauses before any defuse, >=2 CTs, >=1 T.
Assume a shared A/B call and friendly telemetry. Each CT at least 600 units
from the public footprint centroid and >=100 behind the nearest CT is
paired to that leader. Distances here are 3D. No private rival coordinates
or true C4 point enter predictors. Sound is an idealized pooled report
in a step/gun radius (1100/2000 units) without a same-kind friendly cue
in that 125ms bin. No player identity in the report. No wall attenuation
or actual perception labels.

Primary is strict held Brier on first paired occupancy of the true 550u
C4 sphere 1-5 seconds out, fresh progress vs static after movement history,
clock, kit, routes, prior position, pulses and state. Simultaneous alive
occupancy at pause or too soon, exits and no pair all score zero. This is
a proximity proxy for reinforcement, not proof of cover, sight, or intent.
Secondary push requires the trailing player closing 300u on the bomb for
the first time 1-3s ahead, with the front CT alive and no more than 100u
farther out than at the pause when this happens. Live push adds both CTs
alive one second later. Advance requires the trailing CT be alive 1s later
and at least 100u closer to the public site. We test whether a report
starting in the last 250ms after at least 500ms same-type silence can
predict this movement controlling for quarter-second velocity. Any
unobserved future milestone is scored as failure. Projection extrapolates
1s displacement for 1-5s with no path constraints. Reverse, wrong-actor
and previous timing controls preserve current geometry. Intervals resample
series on fixed held predictions. All secondary analyses and call cutoffs
are exploratory.

Output gain is reference minus model Brier for refits. For retrospective
contrasts it is a listener minus peer paired mean in target units. One
call per round at first crossing per model and threshold, ties broken
by highest score then slot. Held splits overlap, no reserve scores. No impact claims.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from fuseclock16 import rounds
from history16 import OUT, development
from kalmiaview16 import design, distances, extract
from rotateroute16 import bootstrap


def outcomes(d, t, center, a, b, idx):
    e = t["e"][idx]
    r = t["r"][e]
    lag = np.full(len(e), 999)
    solo = lag.copy()
    pushlag = lag.copy()
    abandoned = np.zeros(len(e), bool)
    strike = abandoned.copy()
    sustain = np.zeros(len(e), bool)
    lost = sustain.copy()
    seen = sustain.copy()
    progress = np.zeros(len(e), bool)
    fresh = np.zeros((len(t["r"]), 5, 2, 2, 2))
    pulse = np.zeros((len(t["r"]), 5, 2, 2, 2))
    # Report side (+/-) relative to public site, separate latest/prior second.
    for key, start, bomb, z, event in rounds(d):
        ii = np.flatnonzero(r == key)
        if not len(ii):
            continue
        for miss in np.flatnonzero((z == 0).all((1, 2))):
            assert miss > 0
            z[miss] = z[miss - 1]
        for h in np.unique(e[ii]):
            k = int(t["tick"][h] - start)
            assert k >= 128
            w = slice(k - 127, k + 1)
            xyz = z[w, :, 2:5]
            ticks, src, kind = np.where(event[w][:, :, [6, 4]])
            rel = xyz[ticks, src, None] - xyz[ticks, 5:]
            m, c = np.where(norm(rel) <= np.where(kind[:, None] == 0, 1100, 2000))
            dot = (rel[m, c, :2] * (center[h, :2] - xyz[ticks[m], c + 5, :2])).sum(-1)
            report = np.zeros((2, 5, 2, 16, 2), bool)
            report[src[m] // 5, c, kind[m], ticks[m] // 8, (dot >= 0).astype(int)] = True
            anon = report[0] & ~report[1].any(-1, keepdims=True)
            for period, end in enumerate([8, 16]):
                quiet = ~anon[:, :, end - 6 : end - 2].any((2, 3))
                fresh[h, :, period] = anon[:, :, end - 2 : end].any(2) & quiet[:, :, None]
            pulse[h] = anon.reshape(5, 2, 2, 8, 2).sum(3)
            np.testing.assert_array_equal(anon.any(-1).sum(2), t["pulse"][h].sum(-1))
            # True bomb position and future poses used for labels only.
            v = z[k : k + 321, 5:]
            live = v[:, :, 0] > 0
            radial = norm(v[:, :, 2:5] - bomb)
            ring = (radial <= 550) & live
            for j in ii[e[ii] == h]:
                seen[j] = True
                q = a[j]
                if len(v) > 64 and live[64, q]:
                    rho = norm(v[[0, 64], q, 2:5] - center[h])
                    progress[j] = rho[0] - rho[1] >= 100
                near = ring[:, a[j]]
                joint = near & ring[:, b[j]]
                if near.any():
                    solo[j] = near.argmax()
                if joint.any():
                    dt = joint.argmax()
                    lag[j] = dt
                    sustain[j] = dt + 32 < len(ring) and joint[dt : dt + 33].all()
                lost[j] = not live[-1, b[j]]
                # Secondary: substantial progress before lead CT falls back or dies.
                gain = radial[0] - radial[:193]
                moved = live[:193, a[j]] & (gain[:, a[j]] >= 300)
                if moved.any():
                    dt = moved.argmax()
                    pushlag[j] = dt
                    abandoned[j] = not live[dt, b[j]] or gain[dt, b[j]] < -100
                    strike[j] = dt + 64 < len(v) and live[dt + 64, a[j]] and live[dt + 64, b[j]]
    assert seen.all()
    pair = (lag >= 64) & (lag <= 320)
    push = (pushlag >= 64) & (pushlag <= 192) & ~abandoned
    y = dict(
        advance=progress,
        push=push,
        unbacked=(pushlag <= 192) & abandoned,
        live_push=push & strike,
        success=push & t["win"][e],
        pair=pair,
        alone=(solo >= 64) & (solo <= 320),
        hold=pair & sustain,
        loss=lost,
        convert=pair & t["win"][e],
        win=t["win"][e],
    )
    return y, lag, pulse, pushlag, fresh


def prepare(d):
    t = extract(d)
    raw, cols = design(d, t)
    direct, route, center = distances(d, t)
    x = t["x"][:, :, 5:]
    pos = x[..., :3]
    dist = norm(pos - center[:, None, None])
    valid = t["valid"]
    front = np.where(valid, dist[:, -1], np.inf).argmin(1)
    ee, j = t["e"], t["j"]
    off = dist[ee, -1, j]
    idx = np.flatnonzero((off >= 600) & (off - dist[ee, -1, front[ee]] >= 100))
    e, a = ee[idx], j[idx]
    b = front[e]
    y, lag, pulse, pushlag, fresh = outcomes(d, t, center, a, b, idx)
    alt = np.where(valid[e] & (np.arange(5) != a[:, None]), (np.arange(5) - a[:, None]) % 5, 99).argmin(1)
    assert (a != b).all() and (alt != a).all()
    state = raw[np.ix_(idx, cols["static"])]

    def role(i):
        u = x[e, -1, i]
        return np.c_[
            dist[e, -1, i] / 1000,
            route[e, -1, i] / 1000,
            u[:, 5] / 100,
            u[:, 15] > 0,
            u[:, 14] > 0,
            (u[:, 8] > 0) & (u[:, 9] == 0),
            np.log1p(t["own"][e, i].sum(-1)),
        ]

    def motion(i, h, k):
        u, v = pos[e, h, i], pos[e, k, i]
        move = v - u
        angle = np.deg2rad(x[e, k, i, 3])
        axis = center[e] - v
        face = np.cos(np.arctan2(axis[:, 1], axis[:, 0]) - angle)
        speed = norm(move) / 250
        advance = (dist[e, h, i] - dist[e, k, i]) / 250
        return np.c_[
            speed,
            advance,
            speed < 0.1,
            advance > 0.35,
            advance < -0.2,
            face,
            speed * face,
            np.cos(angle - np.deg2rad(x[e, h, i, 3])),
        ]

    def tandem(i, h, k):
        u = motion(i, h, k)
        v = motion(b, h, k)
        return np.c_[u, v, u[:, 1] * v[:, 1], (u[:, 1] > 0.35) & (v[:, 1] > 0.35)]

    def cue(i, period):
        own = np.log1p(pulse[e, i, :, period, :]).reshape(len(e), 4)
        friend = np.log1p(pulse[e, b, :, period, :]).reshape(len(e), 4)
        return np.c_[own, friend]

    m = motion(a, 1, 4)
    now = cue(a, 1)
    past = cue(a, 0)
    summed = np.log1p(np.expm1(now).reshape(len(e), 4, 2).sum(2))

    def react(i):
        # Previous-second report interacts with subsequent progress change.
        old = cue(i, 0)
        prev = motion(i, 0, 1)
        recent = motion(i, 1, 4)
        delta = recent - prev
        return np.c_[
            old[:, :4] * delta[:, 1, None],
            old[:, :4] * delta[:, 0, None],
            old[:, :4] * delta[:, 5, None],
            old[:, 4:] * delta[:, 1, None],
        ]

    def project(i, h=1, k=4, scale=1.0):
        # Freeze positions, extrapolate only the supplied velocity assignment.
        dt = np.arange(1, 6)[None, :, None]
        vel = scale * (pos[e, k] - pos[e, h])
        fromsite = pos[e, -1] - center[e, None]
        left = norm(fromsite[np.arange(len(a)), a, None] + dt * vel[np.arange(len(a)), i, None])
        right = norm(fromsite[np.arange(len(a)), b, None] + dt * vel[np.arange(len(a)), b, None])
        team = np.maximum(left, right)
        progress = dist[e, -1, a, None] - left
        ok = right <= dist[e, -1, b, None] + 100
        return np.c_[
            np.exp(-np.maximum(team - 550, 0) / 250),
            team.min(1) < 550,
            team.min(1) / 1500,
            np.clip(progress[:, 2] / 600, -1, 1),
            ((progress[:, :3] >= 300) & ok[:, :3]).any(1),
        ]

    def tempo(i, period):
        return np.c_[fresh[e, i, period].reshape(len(i), -1), fresh[e, b, period].reshape(len(i), -1)]

    micro = tandem(a, 3, 4)
    basepath = project(a, scale=0)
    terms = dict(
        state=np.c_[state, role(a), role(b), norm(pos[e, -1, a] - pos[e, -1, b]) / 1000],
        lag=tandem(a, 0, 1),
        move=tandem(a, 1, 4),
        swap=tandem(alt, 1, 4),
        old=past,
        fresh=now,
        total=summed,
        other=cue(alt, 1),
        change=react(a),
        peer=react(alt),
        proj=project(a),
        stationary=basepath,
        micro=micro,
        early=tempo(a, 0),
        late=tempo(a, 1),
        alt=tempo(alt, 1),
        stale=project(a, 0, 1),
        off=project(alt),
        reverse=project(a, scale=-1),
    )
    base = "state lag"
    full = base + " move old fresh"
    track = base + " move proj micro"
    specs = dict(
        static=base + " old fresh",
        wrong=base + " swap old fresh",
        full=full,
        nocue=base + " move",
        prior=base + " move old",
        counts=base + " move old total",
        peer=base + " move old other",
        reaction=full + " change",
        placebo=full + " peer",
        project=full + " proj",
        reverse=full + " reverse",
        stale=full + " stale",
        off=full + " off",
        project_silent=base + " move proj",
        frozen=full + " stationary",
        micro=track,
        burst=track + " late",
        earlier=track + " early",
        shifted=track + " alt",
    )
    X, forms = matrix(terms, specs)
    context = dict(
        r=t["r"][e],
        tick=t["tick"][e],
        age=t["age"][e],
        a=a,
        b=b,
        lead=lag,
        pushlag=pushlag,
        progress=m[:, 1] * 250,
        front=dist[e, -1, b],
        back=dist[e, -1, a],
        burst=fresh[e, a, 1].any((1, 2)),
        step=past[:, :2].sum(1) > 0,
        gun=past[:, 2:4].sum(1) > 0,
        old=past[:, :4].sum(1) > 0,
        new=now[:, :4].sum(1) > 0,
    )
    return context, X, forms, y


def matched(d, rows):
    """Retrospective postplant cue contrasts. Never used in predictions.

    Compare two living CTs on the same tick before any CT defuse when
    neither fired nor took damage during the previous 625ms. Require
    silence for both for the same report type for a second before a
    fresh 125ms bin. Exclude friendly same-kind emissions in the onset bin
    from both listeners. Contrast movement before the bin vs after it.
    Exact bomb range used as a retrospective match variable only.
    Near restricts each CT to within 300u of the assumed radius using
    actual nearest source distance as an observer-only sensitivity.
    Balanced restricts the sum of absolute pre-bin differences in
    progress/40, displacement/40, and bomb range/500 to two. Continuous
    post-bin contrasts require both observed alive at +0.5s. Fire
    includes any within half a second, including shortened segments.
    No assumption the control CT could not hear an emission.
    """
    record = []
    for key, _, bomb, z, event in rounds(d):
        for miss in np.flatnonzero((z == 0).all((1, 2))):
            assert miss > 0
            z[miss] = z[miss - 1]
        hp = z[:, :, 0]
        onset = np.flatnonzero(((hp[:, 5:] > 0) & (z[:, 5:, 1] > 0)).any(1))
        n = (int(onset[0]) if len(onset) else len(z)) // 8
        if n <= 10:
            continue
        tt, src, kind = np.where(event[: n * 8][:, :, [6, 4]])
        delta = z[tt, src, None, 2:5] - z[tt, 5:, 2:5]
        prox = np.full((n, 2, 5), np.inf)
        rivals = src < 5
        np.minimum.at(prox, (tt[rivals] // 8, kind[rivals]), norm(delta[rivals]))
        m, c = np.where(norm(delta) <= np.where(kind[:, None] == 0, 1100, 2000))
        bins = np.zeros((2, n, 5, 2), bool)
        bins[src[m] // 5, tt[m] // 8, c, kind[m]] = True
        anon = bins[0] & ~bins[1]
        prior = np.zeros_like(anon)
        for offset in range(1, 9):
            prior[offset:] |= anon[:-offset]
        # Compare onsets vs same-CT-team lack of a report.
        end = np.arange(n) * 8 + 7
        before = np.maximum(end - 40, 0)
        fire = np.cumsum(event[:, 5:, 4], axis=0)
        quiet = (hp[end, 5:] == hp[before, 5:]) & (fire[end] == fire[before])
        risk = (hp[end, 5:] > 0) & quiet & (end[:, None] >= 71) & (hp[end, :5] > 0).any(1)[:, None]
        free = risk[:, :, None] & ~prior & ~bins[1]
        q, i, j, typ = np.where((free & anon)[:, :, None, :] & (free & ~anon)[:, None, :, :])
        if not len(q):
            continue
        h = end[q]
        dist = norm(z[:, 5:, 2:5] - bomb)
        pre = dist[h - 40] - dist[h - 8]
        speed = norm(z[h - 8, 5:, 2:5] - z[h - 40, 5:, 2:5])
        u = np.arange(len(q))

        def contrast(v, u=u, i=i, j=j):
            return v[u, i] - v[u, j]

        cost = np.abs(contrast(pre)) / 40 + np.abs(contrast(speed)) / 40 + np.abs(contrast(dist[h - 8])) / 500
        # Pick one best pre-bin match per cue type and clock.
        match = np.lexsort((cost, q, typ))
        take = match[np.r_[True, np.diff((typ * n + q)[match]) != 0]]
        later = np.minimum(h + 32, len(z) - 1)
        post = dist[h] - dist[later]
        radius = np.where(typ == 0, 1100, 2000)
        inside = radius - prox[q, typ, i]
        outside = prox[q, typ, j] - radius
        assert (inside >= 0).all() and (outside > 0).all()
        near = (inside <= 300) & (outside <= 300)

        def turn(begin, stop, z=z):
            return np.abs((z[stop, 5:, 5] - z[begin, 5:, 5] + 180) % 360 - 180)

        tr0 = turn(h - 40, h - 8)
        tr1 = turn(h, later)
        live = (hp[later, 5:] > 0) & (later == h + 32)[:, None]
        intact = live[u, i] & live[u, j]
        after = fire[later] > fire[h]
        grab = np.column_stack(
            [
                np.full(len(q), key),
                typ,
                cost,
                intact,
                contrast(after.astype(float)),
                contrast(live.astype(float)),
                contrast(pre),
                contrast(post),
                contrast(post - pre),
                contrast(tr0),
                contrast(tr1),
                contrast(tr1 - tr0),
                contrast((live & (post >= 50)).astype(float)),
                after[u, i],
                after[u, j],
                near,
            ]
        )
        record.append(grab[take])
    allpairs = np.vstack(record)
    for k, label in enumerate(["steps", "guns"]):
        for group, m in dict(any=True, balanced=allpairs[:, 2] <= 2, near=allpairs[:, 15] > 0).items():
            sample = allpairs[(allpairs[:, 1] == k) & m]
            for col, stat in enumerate(
                ["fire", "observed", "pre", "post", "change", "turn_pre", "turn_post", "turn_change", "advance"], 4
            ):
                z = sample[sample[:, 3] == 1] if 6 <= col <= 11 else sample
                if not len(z):
                    continue
                r = z[:, 0].astype(int)
                if d.series.iloc[r].nunique() < 5:
                    continue
                rows.append(
                    dict(
                        split="observed",
                        part=group,
                        target=stat,
                        model=label,
                        n=len(r),
                        rounds=len(np.unique(r)),
                        rate=z[:, 13].mean() if col == 4 else np.nan,
                        other=z[:, 14].mean() if col == 4 else np.nan,
                        **bootstrap(d, r)(z[:, col]),
                    )
                )


def study():
    d = development()[0]
    t, X, forms, y = prepare(d)
    rows = []
    r = t["r"]
    ci = bootstrap(d, r)
    nround = len(np.unique(r))
    print("eligible", len(r), nround, "series", d.series.iloc[r].nunique())
    for split, p in forecast(d, t, X, forms, y):
        for target, outcome in y.items():
            loss = {k: (v[target] - outcome) ** 2 for k, v in p.items()}
            for name, pred in p.items():
                ref = {
                    "reaction": "placebo",
                    "placebo": "full",
                    "full": "static",
                    "project_silent": "project",
                    "off": "project",
                    "reverse": "project",
                    "stale": "project",
                    "frozen": "project",
                    "micro": "project_silent",
                    "burst": "micro",
                    "earlier": "burst",
                    "shifted": "burst",
                }.get(name, "full")
                if target not in ("pair", "push", "advance", "win") and name not in (
                    "full",
                    "project",
                    "nocue",
                    "micro",
                    "burst",
                ):
                    continue
                s = ci(loss[ref] - loss[name])
                rows.append(
                    dict(
                        split=split,
                        part="score",
                        target=target,
                        model=name,
                        versus=ref,
                        n=len(r),
                        rounds=nround,
                        rate=outcome.mean(),
                        pred=pred[target].mean(),
                        brier=loss[name].mean(),
                        **s,
                    )
                )
        for label, timing in [("pair", "lead"), ("push", "pushlag")]:
            for model in ("static", "full", "project_silent", "project"):
                q = p[model][label]
                for threshold in (0.3, 0.5, 0.65):
                    h = first(r, t["tick"], q, q >= threshold)
                    if not len(h):
                        continue
                    good = h[y[label][h]]
                    interval = (
                        bootstrap(d, r[h])(y[label][h].astype(float)) if d.series.iloc[r[h]].nunique() >= 5 else {}
                    )
                    rows.append(
                        dict(
                            split=split,
                            part="calls",
                            target=label,
                            model=model,
                            cut=threshold,
                            precision_lo=interval.get("low"),
                            precision_hi=interval.get("high"),
                            n=len(h),
                            rounds=nround,
                            rate=y[label][h].mean(),
                            pred=q[h].mean(),
                            hits=len(good),
                            lead=np.median(t[timing][good]) / 64 if len(good) else np.nan,
                            early=(t[timing][h] < 64).sum(),
                            uncalled=nround - len(h),
                            missed=np.unique(r[y[label]]).size - len(good),
                            bad=len(h) - len(good),
                            unbacked=y["unbacked"][h].sum(),
                            live_push=y["live_push"][h].sum(),
                            won=y["win"][h].mean(),
                            loss=y["loss"][h].mean(),
                            hold=y["hold"][h].mean(),
                            hit_win=y["win"][good].mean() if len(good) else np.nan,
                            eligible_positive_rounds=np.unique(r[y[label]]).size,
                        )
                    )
                    if split == "strict" and threshold == (0.3 if label == "pair" else 0.5) and model == "project":
                        for filt in (y[label][h] & y["win"][h], y["loss"][h] & ~y[label][h]):
                            k = h[filt & t["old"][h]]
                            if not len(k):
                                continue
                            j = k[q[k].argmax()]
                            f = d.iloc[r[j]]
                            print(
                                label,
                                "prior step,gun",
                                t["step"][j],
                                t["gun"][j],
                                f.pair,
                                f["map"],
                                f["round"],
                                f.demo,
                                "CT",
                                t["a"][j] + 1,
                                t["b"][j] + 1,
                                "age tick",
                                t["age"][j],
                                t["tick"][j],
                                "q",
                                q[j],
                                "static",
                                p["static"][label][j],
                                "advance",
                                t["progress"][j],
                                "ranges",
                                t["back"][j],
                                t["front"][j],
                                "lead",
                                t[timing][j],
                                {k: int(v[j]) for k, v in y.items()},
                            )
        for label in ["pair", "push", "advance"]:
            for group, mask in dict(
                old=t["old"],
                burst=t["burst"],
                quiet=~t["new"] & ~t["old"],
                still=np.abs(t["progress"]) < 25,
                advance=t["progress"] > 100,
            ).items():
                if not mask.any() or (split != "strict" and group != "burst"):
                    continue
                s = bootstrap(d, r[mask])
                for model, ref in [("full", "static"), ("full", "nocue"), ("burst", "micro"), ("project", "full")]:
                    q = p[model][label][mask]
                    y0 = y[label][mask]
                    mse = (q - y0) ** 2
                    rows.append(
                        dict(
                            split=split,
                            part=group,
                            target=label,
                            model=model,
                            versus=ref,
                            n=mask.sum(),
                            rounds=len(np.unique(r[mask])),
                            pred=q.mean(),
                            rate=y0.mean(),
                            brier=mse.mean(),
                            **s((p[ref][label][mask] - y0) ** 2 - mse),
                        )
                    )
    matched(d, rows)
    pd.DataFrame(rows).to_csv(OUT / "sugiliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    study()

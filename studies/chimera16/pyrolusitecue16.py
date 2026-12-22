"""Pyrolusite. After a gun kill, who meets the killer next?

Sample preplant development Refuge clocks 0,8,...,64 ticks after an
observed wound. At the first such reading within 0..7 ticks after
an opposing firearm kill, keep a living shooter with a living rival
and no second gun kill by that shooter during those eight ticks.
Require the victim and current survivors to be live at -8 and -16.
Deduplicate the death across anchors. No future pose, plant or length
filter. Multiple episodes per round. All labels start strictly after
the clock and end 96 ticks after the kill or at round end if earlier.

Primary is summed Brier over the next rival in a gun HP exchange with
this killer, or nobody. Tied first exchanges share the residual class.
Compare Motion with Current on strict folds. Also forecast who lands
that hit, a second kill, a gun trade against this killer and a round
win by their team. Double and trade include different rivals, ties and
intervening kills. They need not be the first pair to exchange damage.
Spectator only. No inference of perception, intent or causal advantage.

All eligibility information is available by the reading. The label
deadlines imply 89 to 96 future ticks for each surviving episode.
Blocked means no head, chest or shoulder line to any rival in either
direction. Quiet means no surviving opponent fired in the preceding 16
ticks. Impact uses only the exact death tick. Audio adds gun and step
proxies from 16 through 31 ticks earlier, masked for friendly ambiguity
and paired with alignment change. The radii are 2000 and 1100 units.

Model the first rival against the common no-unique-exchange class with
shared logistic coefficients over living rivals. Normalize odds. Learn
direction only on first exchanges in training and restore all candidate
pairs at test. Shared inputs include resources, range, prior movement, aim, gun HP,
firing and center lines through static walls and estimated smoke. Current
adds shoulder rays, crosshair clearance and competition. Motion adds
projected exposure at 125 and 375 ms at the last 125 ms
velocity. Hold stance, gaze and smoke. Stop linear projections before
head and torso obstructions. No hull, acceleration, floors or penetration.
Reverse negates velocity, Stale uses the prior 125 ms and Wrong uses
another living teammate where possible. Angular error and reported
flash are proxies. Missing reports count as silence.

Integrate the estimated direction over potential outcomes. Conditional
logistic models predict a double, a trade conditional on double, then
the round conditional on both with only the training outcomes. Compare
direct prediction with pairwise feature maxima. Current uses pooled
ridge logistic regression. New feature blocks use one joint Newton
step. Raw uses compact team and killer state. Raw_price and Direct_price
fit a conditional odds ratio for the two kill events and apply the same
win prices. Oracle uses first direction for the gun outcomes or actual
kill outcomes for the round.

After initial results test projecting only the killer or the rival,
and forecast the first-hit timing by 32 ticks versus later on the same
pairs. Late retains early cases in the residual. Timed extends the
double and trade stages with projected timing. First alerts select the
first threshold crossing per round. Lead in seconds on hits. Printed
example slots 0 through 4 are T, 5 through 9 CT.  Strict excludes both teams,
event and map. Series intervals hold predictions fixed. First keeps the
earliest reading per round and lowest shooter slot. Secondary comparisons
exploratory, samples can overlap.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tantalitecue16 import (
    OUT,
    TriangleMesh,
    assess,
    clear,
    clouds,
    degrees,
    development,
    expit,
    eye,
    forecast,
    groups,
    history,
    logistic,
    norm,
    obscured,
    prefix,
    rotate,
    rtcore_scene,
    sight,
    window,
)


def cohort():
    b = history()
    d = development()[0]
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    off = b["off"]
    ix, k = np.where(
        (off[None, :] >= 0)
        & (off[None, :] <= 64)
        & (b["remaining"][:, None] > off)
        & (b["tick"][:, None] + off < b["plant"][:, None])
    )
    r = b["r"][ix]
    t = b["tick"][ix] + off[k]
    keep = np.unique(r * 10**7 + t, return_index=True)[1]
    ix, k, r, t = (v[keep] for v in (ix, k, r, t))
    a, events = window(e, r, t - 8, 8)
    _, tick, p, q, gun, kind, _ = events.T
    kill = (gun == 1) & (kind == 1) & (p >= 0) & (q >= 0) & (p // 5 != q // 5)
    a, tick, p, q = (v[kill] for v in (a, tick, p, q))
    # First available sample for each kill, before any exclusions.
    at = np.unique((r[a] * 10**7 + tick) * 10 + q, return_index=True)[1]
    count = np.bincount(a * 10 + p, minlength=len(t) * 10)
    good = count[a * 10 + p] == 1
    use = at[good[at]]
    a, tick, p, q = (v[use] for v in (a, tick, p, q))
    live = b["x"][ix[a], k[a], :, 5] > 0
    mask = live[np.arange(len(a)), p] & (live & (np.arange(10) // 5 != p[:, None] // 5)).any(1)
    m = np.flatnonzero(mask)
    m = m[np.lexsort((p[m], t[a[m]], r[a[m]]))]
    a, tick, p, q = (v[m] for v in (a, tick, p, q))
    ix, k, r, t = (v[a] for v in (ix, k, r, t))
    times = off[k, None] - np.array([0, 8, 16])
    loc = np.searchsorted(off, times)
    np.testing.assert_array_equal(off[loc], times)
    x = b["x"][ix[:, None], loc]
    row = np.arange(len(p))
    valid = (
        (x[row, 1, q, 5] > 0)
        & (x[row, 2, q, 5] > 0)
        & ((x[:, 0, :, 5] <= 0) | ((x[:, 1, :, 5] > 0) & (x[:, 2, :, 5] > 0))).all(1)
    )
    ix, r, t, tick, p, q, x = (v[valid] for v in (ix, r, t, tick, p, q, x))
    row = np.arange(len(p))
    assert (x[row, 1, q, 5] > 0).all() and not (x[row, 0, q, 5] > 0).any()
    assert ((t - tick >= 0) & (t - tick < 8)).all()
    frame = d.iloc[r].reset_index(drop=True)
    sec = (t - b["start"][ix]) / 64
    art = d.iloc[np.repeat(r, 2)].reset_index(drop=True)
    art["seconds"] = (sec[:, None] - np.array([0, 0.25])).ravel()
    cur = x[:, [0, 2]].reshape(-1, 10, x.shape[-1])
    lines = sight(dict(cur=cur, live=cur[:, :, 5] > 0, frame=art)).reshape(-1, 2, 10, 10)
    frame["seconds"] = sec
    z = dict(r=r, tick=t, age=t - tick, killer=p, victim=q, frame=frame, x=x, seen=lines, **prefix(e, r, t))
    # Labels strictly after the first reading. Keep short rounds.
    i, ev = window(e, r, t, 96)
    _, clock, src, dst, gun, kind, dmg = ev.T
    lag = clock - t[i]
    rival = np.where(src == p[i], dst, src)
    valid = (
        (gun == 1)
        & (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & ((p[i] == src) | (p[i] == dst))
        & (clock <= tick[i] + 96)
    )
    hit = valid & (kind == 0) & (dmg > 0)

    def first(mask):
        out = np.full(len(p), 999)
        np.minimum.at(out, i[mask], lag[mask])
        return out

    hp = first(hit)
    top = hit & (lag == hp[i])
    ties = np.bincount(i[top], minlength=len(p)) > 1
    best = top & ~ties[i]
    role = np.full(len(p), -1)
    role[i[best]] = rival[best]
    outgoing = np.zeros(len(p), bool)
    outgoing[i[best]] = src[best] == p[i[best]]
    double = first(valid & (kind == 1) & (src == p[i]))
    trade = first(valid & (kind == 1) & (dst == p[i]))
    ok = role >= 0
    assert (x[row[ok], 0, role[ok], 5] > 0).all()
    y = dict(role=role, outgoing=outgoing, double=double < 999, trade=trade < 999, win=frame.win.to_numpy() == (p < 5))
    print(
        "cohort",
        len(r),
        len(np.unique(r)),
        np.bincount(t - tick),
        "hp/out/ties/double/trade",
        ok.sum(),
        outgoing.sum(),
        ties.sum(),
        y["double"].sum(),
        y["trade"].sum(),
        flush=True,
    )
    return d, z, y, dict(hp=hp, double=double, trade=trade)


def vectors(x):
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def rays(z, a, s, r):
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    head = eye(now)
    chest = now[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * now[:, :, 11]
    fast = now[:, :, :3] - mid[:, :, :3]
    prior = mid[:, :, :3] - old[:, :, :3]
    other = rotate(now[:, :, 5] > 0)
    modes = dict(
        killer_only=fast,
        rival_only=fast,
        fresh=fast,
        stale=prior,
        reverse=-fast,
        wrong=fast[np.arange(len(now))[:, None], other],
    )
    out = {name: np.zeros((len(a), 2, 2, 4), float) for name in modes}
    current = np.zeros((len(a), 2, 4), float)
    bank = clouds(z["frame"])
    for name, idx in z["frame"].iloc[a].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        n = a[idx]
        f = s[idx]
        g = r[idx]

        def clip(h, c, v, scene=scene):
            speed = norm(v)
            raw = np.ascontiguousarray(v / speed[:, None].clip(0.001), dtype="f")
            raw[speed < 0.001] = [1, 0, 0]
            length = np.minimum(*(scene.run(np.ascontiguousarray(o, dtype="f"), raw, query="DISTANCE") for o in (h, c)))
            return raw * np.minimum(speed, (length - 1).clip(0))[:, None]

        def aperture(o, h, c, actor, n=n, scene=scene):
            # Catch a shoulder exposed next to a hidden center.
            delta = c - o
            perp = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(n), "f")]
            perp *= 12 / norm(perp).clip(1)[:, None]
            forward = vectors(now[n, actor])
            views = []
            angles = []
            for j, point in enumerate((h, c, c + perp, c - perp)):
                open_ = clear(scene, o, point) & ~obscured(bank, n, o, point)
                if j >= 2:
                    open_ &= clear(scene, c, point)
                rel = point - o
                angle = np.rad2deg(np.arccos(((rel * forward).sum(1) / norm(rel).clip(1)).clip(-1, 1)))
                views.append(open_)
                angles.append(np.where(open_, angle, 999))
            best = np.min(angles, 0)
            return np.c_[np.any(views, 0), np.mean(views, 0), np.exp(-best / 12), np.exp(-best / 3)]

        h, c = head[n, f], chest[n, f]
        q, d = head[n, g], chest[n, g]
        current[idx, 0] = aperture(h, q, d, f)
        current[idx, 1] = aperture(q, h, c, g)
        for key, v in modes.items():
            for j, step in enumerate((1, 3)):
                left = clip(h, c, step * v[n, f])
                right = clip(q, d, step * v[n, g])
                if key == "killer_only":
                    right *= 0
                if key == "rival_only":
                    left *= 0
                out[key][idx, 0, j] = aperture(h + left, q + right, d + right, f)
                out[key][idx, 1, j] = aperture(q + right, h + left, c + left, g)
        del scene, mesh, tri
    return current, out


def inputs(z):
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    live = now[:, :, 5] > 0
    a, r = np.where(live & (z["killer"][:, None] // 5 != np.arange(10) // 5))
    s = z["killer"][a]
    victim = z["victim"][a]
    current, future = rays(z, a, s, r)
    aim = degrees(now)
    past = degrees(old)
    shot = np.exp(-z["activity"][:, :, 0] / 12)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    seen = z["seen"][:, 0]
    gap = norm(now[a, s, :3] - now[a, r, :3])
    oldgap = norm(old[a, s, :3] - old[a, r, :3])
    offset = mid[a, victim, :3] - now[a, s, :3]
    spread = now[a, r, :3] - now[a, s, :3]
    cosine = (offset * spread).sum(1) / (norm(offset) * gap).clip(1)
    near = norm(mid[a, victim, :3] - now[a, r, :3])
    base = [
        np.c_[
            z["age"][a] / 8,
            z["frame"].seconds.to_numpy()[a] / 90,
            s < 5,
            np.log1p(gap),
            np.exp(-gap / 500),
            (oldgap - gap) / 80,
            np.exp(-near / 500),
            cosine,
            np.exp((cosine - 1) * 25),
        ]
    ]
    sides = []
    tune = []
    listen = []
    for j, (actor, foe) in enumerate(((s, r), (r, s))):
        u = now[a, actor]
        velocity = norm(u[:, :3] - mid[a, actor, :3])
        prior = norm(mid[a, actor, :3] - old[a, actor, :3])
        facing = np.exp(-aim[a, actor, foe] / 12)
        earlier = np.exp(-past[a, actor, foe] / 12)
        direct = seen[a, actor, foe]
        active = (actor[:, None] // 5 == np.arange(10) // 5) & live[a]
        hit = np.exp(-z["last_hit"][a, actor, foe] / 16)
        burst = shot[a, actor]
        base.append(
            np.c_[
                active.sum(1),
                u[:, 5] / 100,
                u[:, 6] / 100,
                u[:, 7] / 4500,
                u[:, 10],
                u[:, 11],
                u[:, 14] > 0,
                ready[a, actor],
                velocity / 30,
                prior / 30,
                velocity < 4,
                burst,
                hit,
                facing,
                earlier,
                np.exp(-aim[a, actor, foe] / 45),
                direct,
                z["seen"][a, 1, actor, foe],
                direct * facing,
            ]
        )
        alt = (seen[a, :, actor] * np.exp(-aim[a, :, actor] / 10) * ready[a] * (np.arange(10) != foe[:, None])).max(1)
        other = (seen[a, actor] * np.exp(-aim[a, actor] / 10) * (np.arange(10) != foe[:, None])).max(1)
        sides.append(np.c_[current[:, j], alt, other, current[:, j, 2] * burst, current[:, j, 2] * ready[a, actor]])
        # A contender with a recent cue and an intervening improvement in gaze.
        for c, radius in enumerate((1100, 2000)):
            pulse = z["emit"][a, 1, c]
            report = pulse & (norm(old[a, :, :3] - old[a, actor, None, :3]) < radius)
            cue = report[np.arange(len(a)), foe] & ~(report & active & (np.arange(10) != actor[:, None])).any(1)
            listen.append(np.c_[cue, cue * (facing - earlier)])
        tune.append(np.c_[burst, ready[a, actor], facing])
    base = np.column_stack(base)
    static = np.column_stack(sides)

    def probe(mode):
        features = []
        for j in (0, 1):
            v = future[mode][:, j]
            peak = v[:, :, 2].max(1)
            burst, armed, facing = tune[j].T
            features.extend(
                [
                    v[:, :, 0],
                    v[:, :, 2],
                    v[:, :, 1].mean(1),
                    v[:, :, 3].max(1),
                    peak * armed,
                    peak * burst,
                    v[:, :, 0].max(1) * facing,
                ]
            )
        return np.column_stack(features)

    motion = probe("fresh")
    forms = dict(current=static, motion=np.c_[static, motion], audio=np.column_stack([static, motion, *listen]))
    for key in ("stale", "reverse", "wrong", "killer_only", "rival_only"):
        forms[key] = np.c_[static, probe(key)]
    return a, r, base, forms, current, future["fresh"]


def pair_fit(z, y, a, r, base, forms, cv):
    target = y["role"][a] == r
    available = (y["role"][a] < 0) | target
    current = forms["current"]
    x = np.c_[base, current]
    extra = {k: v[:, current.shape[1] :] for k, v in forms.items() if k != "current"}
    train, test = (v[:, a] for v in cv)
    models = []
    for keep, answer in ((available, target), (target, y["outgoing"][a])):
        seen, bank = forecast(x, extra, dict(action=answer), (train & keep, test))
        assert seen.all()
        estimates = bank["action"]
        estimates["current"] = estimates.pop("raw")
        models.append(estimates)
    role = {}
    choice = {}
    direction = {}
    for name, rate in models[0].items():
        prob = rate.clip(1e-10, 1 - 1e-10)
        odds = np.zeros((len(z["r"]), 6))
        odds[a, r % 5] = prob / (1 - prob)
        odds[:, -1] = 1
        mass = odds / odds.sum(1, keepdims=True)
        role[name] = mass
        mix = np.zeros((len(mass), 5))
        mix[a, r % 5] = models[1][name]
        left = mass[:, :5] * mix
        right = mass[:, :5] - left
        choice[name] = np.c_[left, right, mass[:, 5]]
        direction[name] = np.c_[left.sum(1), right.sum(1), mass[:, 5]]
    return role, choice, direction


def summary(z, a, r, base, forms):
    x = z["x"][:, 0]
    shooter = z["killer"]
    row = np.arange(len(x))
    live = x[:, :, 5] > 0
    same = shooter[:, None] // 5 == np.arange(10) // 5
    hp = x[:, :, 5] / 100
    gaze = np.exp(-degrees(x) / 10)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    danger = (z["seen"][:, 0] * gaze * ready[:, :, None]).max(1)
    common = [
        np.c_[
            z["age"] / 8,
            z["frame"].seconds.to_numpy() / 90,
            shooter < 5,
            hp[row, shooter],
            x[row, shooter, 6] / 100,
            x[row, shooter, 7] / 4500,
            ready[row, shooter],
            np.exp(-z["activity"][row, shooter, :3] / 12),
            x[row, shooter, 14] > 0,
        ]
    ]
    for m in (same & live, ~same & live):
        common.append(
            np.c_[
                m.sum(1),
                (m * hp).sum(1),
                (m * x[:, :, 7]).sum(1) / 4500,
                (m * ready).sum(1),
                (m * (x[:, :, 14] > 0)).sum(1),
                (m * danger).max(1),
            ]
        )

    def pool(features):
        peak = np.full((len(x), features.shape[1]), -np.inf)
        np.maximum.at(peak, a, features)
        assert np.isfinite(peak).all()
        return peak

    compact = np.column_stack(common).astype(float)
    direct = np.c_[pool(base), pool(forms["motion"])]
    return compact, direct


def timing(y, a, r, base, forms, choice, lag, cv):
    # Predict the clock only among unique first contacts on training
    # rows. Integrate over first-hit direction at held candidates.
    target = y["role"][a] == r
    early = lag <= 32
    out = y["outgoing"]
    law = {}
    late = {}
    for key in ("current", "motion"):
        x = np.c_[base, forms[key]].astype(float)
        estimates = np.zeros((len(a), 2))
        for tr, te in zip(*cv, strict=True):
            fit = tr[a] & target
            test = te[a]
            train = x[fit]
            mean = train.mean(0)
            sd = train.std(0).clip(0.025)
            xx = ((train - mean) / sd).clip(-5, 5)
            coef = logistic(np.c_[np.ones(len(train)), xx, 5 * out[a[fit]]], early[a[fit]], penalty=100)
            val = coef[0] + ((x[test] - mean) / sd).clip(-5, 5) @ coef[1:-1]
            estimates[test] = expit(val[:, None] + np.array([5 * coef[-1], 0]))
        mass = choice[key]
        side = mass[:, :10].reshape(-1, 2, 5)
        fast = np.zeros_like(side)
        fast[a, :, r % 5] = side[a, :, r % 5] * estimates
        later = side - fast
        law[key] = np.c_[fast.sum(2), later.sum(2), mass[:, 10]]
        late[key] = np.c_[later.sum(1), 1 - later.sum((1, 2))]
    useful = y["role"] >= 0
    recorded = np.c_[out, useful & ~out]
    actual = np.c_[recorded & early[:, None], recorded & ~early[:, None], ~useful]
    after = np.eye(6)[np.where(useful & ~early, y["role"] % 5, 5)]
    return actual, after, law, late


def price(x, direct, y, direction, cv, timed, schedule):
    seen, bank = forecast(x, dict(direct=direct), {k: y[k] for k in ("trade", "double", "win")}, cv)
    assert seen.all()
    n = len(x)
    steps = {k: np.full((n, 4), np.nan) for k in direction}
    steps["timed"] = np.full((n, 4), np.nan)
    for estim in bank.values():
        estim["timed"] = np.full(n, np.nan)
        for name in direction:
            estim[name] = np.full(n, np.nan)
        estim["oracle"] = np.full(n, np.nan)
    for key in ("raw", "direct"):
        steps[key] = np.full((n, 4), np.nan)
        bank["win"][key + "_price"] = np.full(n, np.nan)
    event = np.c_[y["outgoing"], ~y["outgoing"] & (y["role"] >= 0), y["role"] < 0]
    truth = np.eye(4)[y["double"] + 2 * y["trade"]]
    for train, test in zip(*cv, strict=True):
        fit = x[train]
        scale = ((x - fit.mean(0)) / fit.std(0).clip(0.025)).clip(-5, 5)
        design = np.c_[np.ones(n), scale]
        tr = design[train]
        te = design[test]

        def law(target, prior, tr=tr, te=te, train=train):
            coef = logistic(np.c_[tr, 6 * prior[train, 1:]], target[train], penalty=100)
            return expit((te @ coef[: tr.shape[1]])[:, None] + np.r_[0, 6 * coef[tr.shape[1] :]])

        d = law(y["double"], event[:, [2, 0, 1]])[:, [1, 2, 0]]
        odds = law(y["win"], truth)
        # Condition loss of the killer on both first direction and a double.
        coef = logistic(np.c_[tr, 6 * event[train, :2], 6 * y["double"][train]], y["trade"][train], penalty=100)
        logit = (te @ coef[:-3])[:, None] + np.r_[6 * coef[-3:-1], 0]
        no, yes = expit(logit), expit(logit + 6 * coef[-1])
        outcomes = np.stack([(1 - d) * (1 - no), d * (1 - yes), (1 - d) * no, d * yes], 2)
        for name, weights in direction.items():
            pred = (weights[test, :, None] * outcomes).sum(1)
            steps[name][test] = pred
            bank["double"][name][test] = pred[:, 1] + pred[:, 3]
            bank["trade"][name][test] = pred[:, 2] + pred[:, 3]
            bank["win"][name][test] = (pred * odds).sum(1)
        # Exploratory extension: replace the first-hit direction label
        # with four timing and direction categories plus the residual.
        rate = law(y["double"], timed[:, [4, 0, 1, 2, 3]])[:, [1, 2, 3, 4, 0]]
        co = logistic(np.c_[tr, 6 * timed[train, :4], 6 * y["double"][train]], y["trade"][train], penalty=100)
        offset = (te @ co[:-5])[:, None] + np.r_[6 * co[-5:-1], 0]
        lo, hi = expit(offset), expit(offset + 6 * co[-1])
        mix = np.stack([(1 - rate) * (1 - lo), rate * (1 - hi), (1 - rate) * lo, rate * hi], 2)
        timed_pred = (schedule[test, :, None] * mix).sum(1)
        steps["timed"][test] = timed_pred
        bank["trade"]["timed"][test] = timed_pred[:, 2] + timed_pred[:, 3]
        bank["double"]["timed"][test] = timed_pred[:, 1] + timed_pred[:, 3]
        bank["win"]["timed"][test] = (timed_pred * odds).sum(1)
        # Direct marginals plus a fitted conditional odds ratio.
        fit_link = logistic(np.c_[tr, 6 * y["double"][train]], y["trade"][train], penalty=100)
        ratio = np.exp(6 * fit_link[-1])
        for key in ("raw", "direct"):
            f = bank["double"][key][test]
            g = bank["trade"][key][test]
            h = 1 + (ratio - 1) * (f + g)
            both = 2 * ratio * f * g / (h + np.sqrt(h * h - 4 * ratio * (ratio - 1) * f * g))
            joint = np.c_[1 - f - g + both, f - both, g - both, both]
            steps[key][test] = joint
            bank["win"][key + "_price"][test] = (joint * odds).sum(1)
        realised = (outcomes * event[test, :, None]).sum(1)
        bank["double"]["oracle"][test] = realised[:, 1] + realised[:, 3]
        bank["trade"]["oracle"][test] = realised[:, 2] + realised[:, 3]
        bank["win"]["oracle"][test] = (truth[test] * odds).sum(1)
    return event, truth, steps, bank


def report(rows, z, split, task, target, pred, best="motion", idx=None):
    if idx is None:
        idx = np.arange(len(z["r"]))
    sub = {k: v[idx] for k, v in pred.items()}
    for p in sub.values():
        assert np.isfinite(p).all() and p.min() > -1e-6 and p.max() <= 1.000001
        if p.ndim > 1:
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assess(rows, dict(r=z["r"][idx]), z["frame"].iloc[idx], split, task, target[idx], sub, [best])
    print(
        split,
        task,
        len(idx),
        {k: round(float(np.square(p - target[idx]).sum() / len(p)), 6) for k, p in sub.items()},
        flush=True,
    )


def calls(rows, z, y, lead, role, bank, current, fresh, a, r):
    score = role["motion"][:, :5].max(1)
    guess = (1 - z["killer"] // 5) * 5 + role["motion"][:, :5].argmax(1)
    for task, prob, flag, threshold, lag in (
        ("rival", score, guess == y["role"], 0.35, lead["hp"]),
        ("trade", bank["trade"]["motion"], y["trade"], 0.3, lead["trade"]),
    ):
        candidates = np.flatnonzero(prob >= threshold)
        first = candidates[np.unique(z["r"][candidates], return_index=True)[1]]
        hit = first[flag[first]]
        miss = first[~flag[first]]
        rows.append(
            dict(
                split="strict",
                scope="first_call",
                task=task,
                n=len(first),
                threshold=threshold,
                rounds=len(np.unique(z["r"])),
                model="motion",
                hits=len(hit),
                forecast=prob[first].mean(),
                observed=flag[first].mean(),
                lead_s=np.median(lag[hit]) / 64,
                lead32=(lag[hit] >= 32).sum(),
            )
        )
        print("calls", task, len(first), len(hit), prob[first].mean(), np.median(lag[hit]) / 64, flush=True)
        if task != "rival":
            continue
        for v in (hit, miss, hit[lag[hit] >= 32]):
            if not len(v):
                continue
            i = v[(prob[v] - role["current"][v, guess[v] % 5]).argmax()]
            key = np.flatnonzero((a == i) & (r == guess[i])).item()
            row = z["frame"].iloc[i]
            print(
                "example",
                row.series,
                row.demo,
                row["round"],
                z["tick"][i],
                z["age"][i],
                z["killer"][i],
                z["victim"][i],
                guess[i],
                y["role"][i],
                lag[i],
                y["outgoing"][i],
                lead["double"][i],
                lead["trade"][i],
                y["win"][i],
                round(role["current"][i, guess[i] % 5], 4),
                round(prob[i], 4),
                current[key, :, 0],
                fresh[key, :, :, 0].ravel(),
                flush=True,
            )


def main():
    d, z, y, lead = cohort()
    a, r, base, forms, current, fresh = inputs(z)
    compact, direct = summary(z, a, r, base, forms)
    blocked = np.ones(len(compact), bool)
    blocked[a[current[:, :, 0].max(1) > 0]] = False
    quiet = np.ones(len(compact), bool)
    quiet[a[z["activity"][a, r, 0] < 16]] = False
    ok = y["role"] >= 0
    named = np.eye(6)[np.where(ok, y["role"] % 5, 5)]
    both = np.eye(11)[np.where(ok, y["role"] % 5 + 5 * (~y["outgoing"]), 10)]
    print("pair inputs", len(a), base.shape, compact.shape, "blocked", blocked.sum(), flush=True)
    rows = []
    for split, cv in groups(d, z):
        role, choice, direction = pair_fit(z, y, a, r, base, forms, cv)
        report(rows, z, split, "rival", named, role)
        report(rows, z, split, "direction_rival", both, choice)
        for name, mask in (("blocked", blocked), ("quiet", quiet), ("impact", z["age"] == 0)):
            report(rows, z, split, "rival_" + name, named, role, idx=np.flatnonzero(mask))
        timed, late, clock, delayed = timing(y, a, r, base, forms, choice, lead["hp"], cv)
        report(rows, z, split, "clock", timed, clock)
        report(rows, z, split, "late", late, delayed)
        event, truth, steps, bank = price(compact, direct, y, direction, cv, timed, clock["motion"])
        report(rows, z, split, "direction", event, direction)
        report(rows, z, split, "joint", truth, steps)
        for k in bank:
            report(rows, z, split, k, y[k], bank[k])
        report(
            rows,
            z,
            split,
            "win",
            y["win"],
            {k: bank["win"][k] for k in ("direct_price", "raw", "raw_price", "motion")},
            best="direct_price",
        )
        if split == "strict":
            calls(rows, z, y, lead, role, bank, current, fresh, a, r)
    pd.DataFrame(rows).to_csv(OUT / "pyrolusitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

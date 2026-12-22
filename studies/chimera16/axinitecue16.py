"""Axinite. Can a trail of anonymous step bearings improve predictions
of returning fire after a teammate is wounded? Development only.

Use Zirconolite's impact clocks, eligibility and delayed gun forecast.
Fix the primary before scoring. At 16 ticks of peer delay, assess helper
firearm damage to the shooter by +128 vs earlier round end, strict
Brier of Mobile against Report. Keep all quiet helpers, including cases
with no subsequent movement, survival, discharge, or any simulated cue.
Both see the same speaker counts and angular summaries, current own
telemetry and delayed gun memory. The model does not observe which
enemy produced a step. The tactical mechanism and other endpoints are
exploratory. These proxies do not establish actual sound, hearing,
communication or intent. This is an offline spectator sensitivity study.

At impact on the wounded player, other living helpers are quiet if they
did not fire or receive damage in -31..0 and have no estimated enemy
screen at zero. All eligible helpers are scored, including ones in the
same round. Buffer is Zirconolite's 24-tick peer gun buffer, retaining
the helper's current own observations. Report adds anonymous opponent
steps from ALL non-victim allies including the helper, -63..-16 at
delay 16 and -47..0 at delay 0. Gun sharing also uses this delay.
Step records come from player_sound, keep only within nominal 1100
units, drop an 8-tick bin with any nearby friendly step from another
player. Interpolation for range and azimuth uses poses no later than
dispatch. Quantize to 30 degree sectors referenced to dispatch yaw.
Share step timestamps at demo precision, an optimistic assumption.
Drop player identity and explicit range. Report uses timing, counts
and angular moments including world bearings relative to the listener.

Mobile tests 160 hypothetical gun locations around the wounded ally.
Reconstruct each location's step bearings at the reported ticks using
standing or eight directions at 200 units/s on flat ground. Report
poses use the dispatch pose. This does not model traversability.
Match the nearest sector per listener and multiply support across
listeners for each step tick, allowing for unrelated steps. Marginalize
over velocities, update location weights, summarize bearing, cover,
motion and alignment. Input gun estimates are shared by all variants.
Static keeps stationary, Fan marginalizes without direction estimates,
Reverse mirrors the age of each pulse within the 48-tick history,
Wrong reassigns directions to peers and Rotate shifts them 90 degrees.

For Motion, independently fit the past half-second displacement of
the wound shooter in the helper's frame divided by 100. Velocity uses
the unfitted estimate for the same target, Direction the shooter's
sine/cosine bearing. Neither true shooter identity nor movement enters
the forecasts. Stepped targets any recorded step of that shooter in
the history. Heard marks a matching simulated cue to this helper only.
Labels are for evaluation or outer training, never sample selection
for the main comparison. Use strict team, event and map exclusion,
team/event and map refits. Positive gain reduces squared error.
Bootstrap intervals fix fits and resample whole development series.

After initial results, Cross approximates independent possible step
origins per tick by least squares, with weaker constraints along the
reported directions than across. Misplace uses peers' reporting poses.
Joined adds these estimates to Mobile. Short removes opponent step
messages beyond 600 units, Blocked removes them there only when an
eye-to-foot ray is blocked, Recent retains just the latest 24 ticks.
Original friendly masking remains fixed. Near_count and Both use
the extra 600-unit cutoff as an optimistic range sensitivity. The
near cut uses simulated distance and cannot be presumed observable.

All events stop at +128 or round end. Safe requires helper survival
after damage, Trade their gun kill of the shooter after that opponent
gun kills the recipient and helper survival. Delayed requires the first
helper shot >=32 ticks later by return damage. Pressure requires the
helper taking gun damage before first firing. Outside also requires
the initial incoming damage be from another opponent. Hurt is any gun
damage taken. Turn and Toward use Labradorite's through +32 criteria.
Calls take the first crossing per round and endpoint, highest model
score at ties. Lead is median seconds to correct events. Second counts
correct calls at least one second early. Examples are retrospective.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, eye, norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import cosine, sine
from onyxcue16 import alerts
from peonycue16 import slot
from tourmalinitecue16 import listener, pooled, routes
from zirconolitecue16 import compass, foundation, load, packets, partial_ridge, sources, support


def prepare(t, c):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    step = raw[(raw[:, 5] == 3) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(step[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - step[pos, 1]
    src = step[pos, 2]
    ok = (age >= 0) & (age <= 63)
    u, age, src = u[ok], age[ok], src[ok]
    g = c["g"]
    n = t["size"][u]
    j = np.repeat(np.arange(len(u)), n)
    index = t["begin"][u[j]] + np.arange(len(j)) - (n.cumsum() - n)[j]
    assert np.all(g[index] == u[j])
    rec = c["j"][index]
    right = off.searchsorted(-age[j])
    left = right - 1
    alpha = ((-age[j] - off[left]) / (off[right] - off[left]))[:, None]

    def pos(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    listeners = pos(rec)
    delta = pos(src[j]) - listeners
    valid = (norm(delta) <= 1100) & (src[j] != rec)
    tag = 8 * index + age[j] // 8
    friend = (src[j] // 5) == (rec // 5)
    mask = np.bincount(tag[valid & friend], minlength=8 * len(g)) > 0
    keep = valid & ~mask[tag]
    i = index[keep]
    dt = age[j[keep]]
    az = angle(delta[keep])
    # Timing availability is constrained by the end of each dispatch.
    # This stress test drops simulated long, occluded footsteps.
    from hematitecue16 import mesh_for
    from sight16 import clear

    q1 = listeners[keep].copy()
    q2 = q1 + delta[keep]
    q1[:, 2] += 56
    q2[:, 2] += 4
    wide = np.zeros(len(q1), bool)
    maps = t["frame"]["map"].to_numpy()[g[i]]
    for arena in np.unique(maps):
        scene, mesh, tri = mesh_for(arena)
        ids = np.flatnonzero(maps == arena)
        wide[ids] = clear(scene, q1[ids], q2[ids])
        del scene, mesh, tri
    near = norm(delta[keep]) <= 600
    q = ((az - c["yaw"][i] + 15) // 30).astype(int) % 12
    rows = np.zeros((len(g), 8, 12), bool)
    rows[i, dt // 8, q] = True
    np.testing.assert_array_equal(rows[:, :4], c["audio"][:, 0])
    y = t["k"]
    truth = (x[np.arange(len(y)), 5, y, :2] - x[np.arange(len(y)), 1, y, :2])[g] / 100
    yaw = c["yaw"]
    dx = truth[:, 0] * cosine(yaw) + truth[:, 1] * sine(yaw)
    dy = truth[:, 1] * cosine(yaw) - truth[:, 0] * sine(yaw)
    # Delay discipline applies to acquisition and packet readiness.
    per_age = {}
    for d in (0, 16):
        valid = (dt >= d) & (dt < d + 48)
        assert (off[right[keep][valid]] <= -d).all()
        pose = c["p"][:, off.searchsorted(-d)]
        sector = ((az[valid] - pose[i[valid], 3] + 15) // 30).astype(int) % 12

        def bundle(test, valid=valid, sector=sector, pose=pose):
            a, b, k = np.unique(np.c_[i[valid][test], dt[valid][test], sector[test]], axis=0).T
            return dict(i=a, age=b, sector=k, pose=pose)

        plain = bundle(np.ones(len(sector), bool))
        blocked = bundle((wide | near)[valid])
        short = bundle(near[valid])
        recent = bundle(dt[valid] < d + 24)
        observed = (age >= d) & (age < d + 48) & (src == y[u])
        # These are diagnostic labels only.
        same = np.bincount(u[observed], minlength=len(y))[g] > 0
        w = keep.copy()
        w[keep] = valid
        heard = np.bincount(index[w & (src[j] == y[u[j]])], minlength=len(g)) > 0
        per_age[d] = dict(**plain, same=same, heard=heard, blocked=blocked, short=short, recent=recent)
    return per_age, np.c_[dx, dy]


def compass_cards(t, card):
    # Merge only exact simultaneous timestamps, with no source identifier.
    g = t["g"]
    i = card["i"]
    tick = card["age"]
    code = (g[i] * 64 + tick) * len(g) + i
    one, ix, rev = np.unique(code, return_index=True, return_inverse=True)
    pulse, first = np.unique(one // len(g), return_index=True)
    group, which = np.unique(pulse // 64, return_index=True)
    assert (one // len(g) == g[i[ix]] * 64 + tick[ix]).all()
    return dict(group=group, which=which, first=first, rev=rev, pulse=pulse, ix=ix)


def evidence(t, targets, card, delayed, variant):
    i = card["i"]
    if variant == "wrong":
        i = t["wrong"][i]
    pose = card["pose"][i]
    center = pose[:, 3] + 30 * card["sector"]
    if variant == "rotate":
        center = center + 90
    g = t["g"][i]
    info = compass_cards(t, card)
    origin = eye(pose)
    points = targets[g]
    delta = points - origin[:, None]
    # Relative bearing and reach for each possible fanned source.
    ux = cosine(center).astype("f")[:, None]
    uy = sine(center).astype("f")[:, None]
    dx, dy = delta[:, :, 0], delta[:, :, 1]
    z2 = delta[:, :, 2] ** 2
    offsets = card["age"]
    if variant == "reverse":
        offsets = 2 * delayed + 47 - offsets
    age = (offsets.astype("f") / 64)[:, None]
    angles = np.arange(8) * 45
    vx = np.r_[0.0, cosine(angles)].astype("f")
    vy = np.r_[0.0, sine(angles)].astype("f")
    n = len(vx) if variant != "static" else 1
    avg = np.zeros(targets.shape[:2], dtype="f")
    sx = np.zeros_like(avg)
    sy = np.zeros_like(avg)
    confidence = np.zeros_like(avg)
    order = np.argsort(info["rev"], kind="stable")
    idx = np.unique(info["rev"][order], return_index=True)[1]
    # Each report may include several sectors if different enemies
    # move on the same tick. Keep the best match per listener.
    for j in range(n):
        a = dx - age * vx[j] * 200
        b = dy - age * vy[j] * 200
        r2 = a * a + b * b
        agreement = (a * ux + b * uy) / np.maximum(np.sqrt(r2), 1)
        bearing = np.exp(-30 * np.maximum(0.966 - agreement, 0))
        reach = np.clip((1190 - np.sqrt(r2 + z2)) / 180, 0, 1)
        match = np.maximum.reduceat((bearing * reach)[order], idx, axis=0)
        logits = np.add.reduceat(np.log(0.04 + 0.96 * match), info["first"], axis=0)
        # Floor for unrelated pulses. Average within an injury to
        # prevent prolific emissions from dominating the gun support.
        strength = np.log1p(6 * np.exp(0.72 * logits))
        total = np.add.reduceat(strength, info["which"], axis=0)
        count = np.diff(np.r_[info["which"], len(strength)])
        weight = np.exp(total / np.sqrt(count[:, None].astype("f")))
        group = info["group"]
        avg[group] += weight
        sx[group] += vx[j] * weight
        sy[group] += vy[j] * weight
        if j == 0:
            confidence[group] = weight
    avg[avg == 0] = 1
    sx /= avg
    sy /= avg
    avg[info["group"]] /= n
    confidence[confidence == 0] = 1
    return np.log(avg), sx, sy, np.log(confidence)


def landmarks(t, c):
    # Labels only. Ties with the discharge are not counted as getting hit first.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    r, tick, i, j, gun, kind, val = raw.T
    hp = raw[(gun == 1) & (kind == 0) & (val > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)]
    lo, hi = np.searchsorted(hp[:, 0], [t["r"], t["r"] + 1])
    size = hi - lo
    u = np.repeat(np.arange(len(lo)), size)
    row = np.arange(len(u)) + (lo - size.cumsum() + size)[u]
    lag = hp[row, 1] - t["tick"][u]
    hit = (lag > 0) & (lag <= 128)

    def first(q):
        result = np.full((len(lo), 10), 999)
        np.minimum.at(result, (u[q], hp[row[q], 3]), lag[q])
        return result[c["g"], c["j"]]

    hurt = first(hit)
    source = first(hit & (hp[row, 2] == t["k"][u]))
    c["hurt"] = hurt
    return np.c_[hurt < c["shot"], (hurt < c["shot"]) & (source > hurt), hurt < 999]


def crossing(t, c, h, card, wrong=False):
    # Soft intersection of simultaneous reported rays. The wider
    # along-ray uncertainty reflects unknown source distance.
    i = card["i"]
    if wrong:
        i = t["wrong"][i]
    pose = card["pose"]
    g = c["g"]
    key, rev = np.unique(g[i] * 64 + card["age"], return_inverse=True)
    center = pose[i, 3] + 30 * card["sector"]
    a, b = cosine(center), sine(center)
    xx = 1 + 8 * b * b
    yy = 1 + 8 * a * a
    xy = -8 * a * b

    def add(x):
        return np.bincount(rev, weights=x)

    dx = add(xx * pose[i, 0] + xy * pose[i, 1] + 650 * a)
    dy = add(xy * pose[i, 0] + yy * pose[i, 1] + 650 * b)
    xx, xy, yy = map(add, (xx, xy, yy))
    det = xx * yy - xy * xy
    x = (yy * dx - xy * dy) / det
    y = (xx * dy - xy * dx) / det
    w = key // 64
    nr = t["size"][w]
    q = np.repeat(np.arange(len(key)), nr)
    j = t["begin"][w[q]] + np.arange(len(q)) - (nr.cumsum() - nr)[q]
    delta = np.c_[x[q], y[q]] - pose[j, :2]
    dist = norm(delta)
    near = np.exp(-dist / 550)
    multi = np.bincount(rev)[q] >= 2
    front = cosine(angle(delta) - c["yaw"][j])
    n = len(g)

    def best(v):
        m = np.zeros(n)
        np.maximum.at(m, j, v)
        return m

    def total(v):
        return np.bincount(j, weights=v, minlength=n)

    shared = best(near * multi)
    return np.c_[
        best(near),
        shared,
        best(near * (dist < 600)),
        total(dist < 600),
        total(near),
        total(near * multi),
        best(near) * h["near"],
        shared * h["near"],
        best(near * (1 - front)),
        best(near * (1 + front)),
        best(near * (1 - front) * multi),
    ]


def direct(t, c, h, card):
    # Same exact times, pooled counts and world azimuths without
    # intersecting hypothetical source positions.
    i = card["i"]
    g = c["g"]
    n = len(g)
    stamp = g[i] * 64 + card["age"]
    center = card["sector"] * 30 + card["pose"][i, 3]
    pulses, counts = np.unique(stamp, return_counts=True)
    listeners = np.bincount(i, minlength=n)

    def all_once(values):
        return np.add.reduceat(values, t["begin"])[g]

    events = np.bincount(pulses // 64, minlength=len(t["r"]))[g]
    very = np.bincount(pulses // 64, weights=(counts >= 2), minlength=len(t["r"]))[g]
    total = all_once(listeners)
    nearest = np.full(n, 99)
    np.minimum.at(nearest, i, card["age"])
    team_age = np.minimum.reduceat(nearest, t["begin"])[g]
    a = np.bincount(i, weights=cosine(center), minlength=n)
    b = np.bincount(i, weights=sine(center), minlength=n)
    f = cosine(c["yaw"])
    s = sine(c["yaw"])
    u, v = all_once(a), all_once(b)
    scale = np.maximum(total, 1)
    forward = (u * f + v * s) / scale
    lateral = (v * f - u * s) / scale
    return np.c_[
        events,
        np.minimum(very, 3),
        listeners,
        all_once(listeners > 0),
        np.log1p(total),
        total > 0,
        nearest / 100,
        team_age / 100,
        forward,
        lateral,
        np.hypot(forward, lateral),
        forward * h["near"],
        lateral * h["near"],
        (a * f + b * s) / np.maximum(listeners, 1),
        (b * f - a * s) / np.maximum(listeners, 1),
        (total > 0) * h["near"],
        (events > 0) * h["front"],
    ]


def estimate_moment(mass, vx, vy, g, c):
    p = np.exp(mass - mass.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    x = np.einsum("ij,ij->i", p, vx[g])
    y = np.einsum("ij,ij->i", p, vy[g])
    f = cosine(c["yaw"])
    s = sine(c["yaw"])
    return np.c_[x * f + y * s, y * f - x * s, np.hypot(x, y)]


def framework(t, c, cards, truth):
    pack, burst = packets(t, c)
    z = routes(t, c)
    g = c["g"]
    prior, estimate = support(z, t)
    local = prior + listener(z, pack[0][0])
    solo = estimate(local)
    common, h = foundation(t, c, estimate(prior), solo)
    xy = sources(t)
    y = c["y"]
    delayed = y["hit"] & (c["shot"] >= 32) & (c["shot"] <= c["hit"])
    post = np.c_[y["hit"], y["trade"], y["clean"], delayed, y["toward"], c["turn"] > 0, c["turn"] < 0, c["turn"] == 0]
    danger = landmarks(t, c)
    folds = {}
    for d in [16, 0]:
        card = cards[d]
        gun, _, pose, _, memory = pack[d]
        observed = compass(xy[g], pose) if d else z
        any_gun = memory.any(1)
        others = np.bincount(g, weights=any_gun)[g] - any_gun
        init = local + pooled(t, listener(observed, memory))
        baseline = estimate(init)
        x = np.c_[common, others, others * h["near"], 2 * (baseline - solo)]
        target = np.c_[post, card["same"], truth, danger].astype(float)
        model = partial_ridge(t, c, x, target)
        sets = {}
        moments = {}
        angles = {"buffer": baseline[:, :2]}
        commit = {"all": card}
        if d:
            commit.update({k: card[k] for k in ["short", "blocked", "recent"]})

        def fit(name, features, model=model, sets=sets):
            pred = model(features, None)
            for split, (p, _) in pred.items():
                p[:, :9] = p[:, :9].clip(0.0001, 0.9999)
                p[:, 11:] = p[:, 11:].clip(0.0001, 0.9999)
                p[:, 5:8] /= p[:, 5:8].sum(1, keepdims=True)
                sets.setdefault(split, {})[name] = p

        fit("buffer", np.zeros((len(g), 0)))
        sensors = {}
        for kind, e in commit.items():
            control = direct(t, c, h, e)
            sensors[kind] = control[:, 0] > 0
            prefix = "" if kind == "all" else kind + "_"
            fit(prefix + "report", control)
            if kind == "all":
                rays = crossing(t, c, h, e)
                fit("cross", np.c_[control, rays])
                fit("misplace", np.c_[control, crossing(t, c, h, e, True)])
                if d:
                    small = direct(t, c, h, commit["short"])
                    fit("both", np.c_[control, small])
                    fit("near_count", np.c_[control, small[:, [0, 1, 2, 3, 4, 5, 6, 7]]])
            versions = ("mobile", "wrong", "rotate", "reverse") if not prefix else ("mobile",)
            for v in versions:
                logits, sx, sy, stationary = evidence(t, xy, e, d, v)
                mapped = init + logits[g]
                profile = estimate(mapped)
                step = 2 * (profile - baseline)
                shift = estimate_moment(mapped, sx, sy, g, c)
                drift = 4 * np.c_[shift, shift * h["near"][:, None], shift * profile[:, 5, None]]
                if not prefix:
                    moments[v] = shift
                    angles[v] = profile[:, :2]
                fit(prefix + v, np.c_[control, step, drift])
                if v == "mobile" and not prefix:
                    fit("joined", np.c_[control, step, drift, rays])
                    static = estimate(init + stationary[g])
                    angles["static"] = static[:, :2]
                    fit("static", np.c_[control, 2 * (static - baseline)])
                    fit("fan", np.c_[control, step])
        if d == 16:
            brier = ((sets["strict"]["buffer"][:, 0] - target[:, 0])[c["ok"]] ** 2).mean()
            assert abs(brier - 0.037428) < 0.000001, brier
        print("done", d, int((sensors["all"] & c["ok"]).sum()), flush=True)
        folds[d] = dict(
            pred=sets, moments=moments, angles=angles, truth=target, sensors=sensors, burst=burst, weapon=others > 0
        )
    return folds


def score(t, c, cards, folds, rows):
    g = c["g"]
    clean = c["ok"]
    xyz = np.c_[sine(c["target"]), cosine(c["target"])]
    roles = {
        "hit": slice(0, 1),
        "trade": slice(1, 2),
        "safe": slice(2, 3),
        "delayed": slice(3, 4),
        "toward": slice(4, 5),
        "turn": slice(5, 8),
        "stepped": slice(8, 9),
        "motion": slice(9, 11),
        "pressure": slice(11, 12),
        "outside": slice(12, 13),
        "hurt": slice(13, 14),
    }

    def compare(arm, ref, delay, split, test, group, m, truth, est, other):
        i = np.flatnonzero(m)
        if len(i) < 80:
            return
        loss = ((truth[i] - est[i]) ** 2).sum(1)
        prev = ((truth[i] - other[i]) ** 2).sum(1)
        extra = {}
        if truth.shape[1] == 1:
            extra.update(events=truth[i].sum(), mean=truth[i].mean(), expected=est[i].mean())
        rows.append(
            dict(
                test=test,
                delay=delay,
                split=split,
                model=arm,
                ref=ref,
                subset=group,
                n=len(i),
                wounds=len(np.unique(g[i])),
                err=loss.mean(),
                prev=prev.mean(),
                gain=(prev - loss).mean(),
                **extra,
                **stats(c["f"].iloc[i], prev - loss),
            )
        )

    for d, s in folds.items():
        sensory = s["sensors"]["all"]
        card = cards[d]
        sets = {
            "all": clean,
            "reports": clean & sensory,
            "none": clean & ~sensory,
            "heard": clean & card["heard"],
            "source": clean & card["same"],
            "different": clean & ~card["same"],
            "moving": clean & (norm(s["truth"][:, 9:11]) > 0.5),
            "no_burst": clean & ~s["burst"],
            "near": clean & (c["near"] > np.exp(-600 / 650)),
            "no_gun": clean & ~s["weapon"],
            "both": clean & s["weapon"] & sensory,
            "step_only": clean & ~s["weapon"] & sensory,
        }
        for subset, m in sets.items():
            if subset in ["all", "reports", "source", "different", "step_only", "heard", "moving"]:
                for k, r in [("mobile", "buffer"), ("mobile", "static"), ("mobile", "wrong"), ("mobile", "reverse")]:
                    compare(k, r, d, "fixed", "direction", subset, m, xyz, s["angles"][k], s["angles"][r])
                for r in ["zero", "reverse", "wrong"]:
                    p = s["moments"]["mobile"][:, :2]
                    q = s["moments"][r][:, :2] if r != "zero" else np.zeros_like(p)
                    compare("mobile", r, d, "fixed", "velocity", subset, m, s["truth"][:, 9:11], p, q)
        primary = [
            ("cross", "report"),
            ("cross", "misplace"),
            ("joined", "mobile"),
            ("mobile", "report"),
            ("mobile", "buffer"),
            ("mobile", "static"),
            ("mobile", "wrong"),
            ("mobile", "rotate"),
            ("mobile", "reverse"),
            ("report", "buffer"),
            ("mobile", "fan"),
        ]
        if d:
            primary.extend(
                [("both", "report"), ("near_count", "report"), ("both", "near_count"), ("short_mobile", "buffer")]
            )
        for key in ["short", "blocked", "recent"]:
            if key not in s["sensors"]:
                continue
            primary.extend([(key + "_mobile", key + "_report"), (key + "_mobile", "mobile")])
        for split, bank in s["pred"].items():
            for test, a in roles.items():
                for arm, ref in primary:
                    if test not in ["hit", "trade", "stepped", "motion", "pressure", "outside", "hurt"] and (
                        arm,
                        ref,
                    ) not in {("mobile", "report"), ("mobile", "buffer"), ("mobile", "static")}:
                        continue
                    for group, m in sets.items():
                        if group != "all" and (
                            split != "strict"
                            or test not in ["hit", "trade", "motion"]
                            or (arm, ref) not in {("mobile", "report"), ("mobile", "static")}
                        ):
                            continue
                        compare(arm, ref, d, split, test, group, m, s["truth"][:, a], bank[arm][:, a], bank[ref][:, a])


def audit(t, c, folds, cards, rows):
    g = c["g"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    m = c["ok"]
    f = c["f"]
    bank = folds[16]["pred"]["strict"]
    truth = folds[16]["truth"]
    for test, index, time, threshold in [
        ("hit", 0, "hit", 0.30),
        ("trade", 1, "killed", 0.10),
        ("pressure", 11, "hurt", 0.15),
        ("outside", 12, "hurt", 0.10),
    ]:
        y = truth[:, index].astype(bool)
        lag = c[time]
        for key in ["buffer", "report", "mobile", "cross", "joined", "short_mobile", "both", "near_count"]:
            p = bank[key][:, index]
            at = alerts(z, 0, m & (p >= threshold), p)
            if len(at) < 10:
                continue
            correct = at[y[at]]
            rows.append(
                dict(
                    test="calls_" + test,
                    threshold=threshold,
                    delay=16,
                    model=key,
                    split="strict",
                    n=len(at),
                    events=len(correct),
                    mean=y[at].mean(),
                    expected=p[at].mean(),
                    second=(lag[correct] >= 64).sum(),
                    lead=np.median(lag[correct]) / 64 if len(correct) else np.nan,
                    **stats(f.iloc[at], y[at].astype(float)),
                )
            )
    # Examples use events to illustrate good and bad revisions retrospectively.
    for model, ref in [("mobile", "report"), ("cross", "report"), ("short_mobile", "buffer")]:
        for title, index, use in [
            ("safe", 0, c["y"]["trade"]),
            ("miss", 0, ~c["y"]["hit"]),
            ("pressure", 11, truth[:, 11] > 0),
        ]:
            p = bank[model][:, index]
            delta = p - bank[ref][:, index]
            ids = alerts(z, 0, m & (p >= 0.08) & folds[16]["sensors"]["all"], p)
            eligible = ids[use[ids]]
            if not len(eligible):
                continue
            i = eligible[np.argmax(delta[eligible])]
            w = g[i]
            rec = f.iloc[i]
            card = cards[16]
            ages = np.unique(card["age"][g[card["i"]] == w])
            print(
                "EX",
                title,
                model,
                rec.series,
                rec.demo,
                int(rec["round"]),
                z["r"][i],
                z["tick"][i],
                slot(c["j"][i]),
                slot(t["k"][w]),
                "ally",
                slot(t["v"][w]),
                "ages",
                ages,
                "same",
                card["same"][i],
                "heard",
                card["heard"][i],
                "p/ref",
                round(p[i], 3),
                round(p[i] - delta[i], 3),
                "turn shot hit vfall kill lost hurt",
                *(int(c[k][i]) for k in ("lead", "shot", "hit", "victim_fell", "killed", "lost", "hurt")),
                flush=True,
            )


def main():
    t, c = load()
    cards, truth = prepare(t, c)
    folds = framework(t, c, cards, truth)
    rows = []
    score(t, c, cards, folds, rows)
    audit(t, c, folds, cards, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axinitecue.csv", index=False, float_format="%.9f")
    print(
        df.loc[
            (df.test == "hit") & (df.subset == "all") & (df.split == "strict") & (df.delay == 16),
            ["model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

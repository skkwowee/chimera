"""Redbud. Are defender step reports useful beyond proximity?

The primary contrast is pick / heard / give / report vs geometry.
CT only, quiet preplant 5v5. Quince labels exclude any friendly
gunshot, gun HP or death before +64 ticks from positive examples.
A successful name must uniquely deal first firearm HP by +320.
Every eligible clock is scored whether or not contact follows.
Held teams, event and map excluded from each fit. Tied predictions
receive fractional credit. Brier is summed over all five defenders.
Forecast intervals bootstrap series with fixed predictions. All secondary
probes exploratory. Development only.

Base, own, previous, peer and reaction use only friendly side history,
potential screen reports and anonymous pulse estimates as in Quince.
The additional geometry models are spectator diagnostics only. Geometry includes
current and past distances, heading, closure, opposing speed and aim,
and sampled visibility. Report adds anonymous step bins. Shift places
each T step at a different living T's location. Short and long use 850 and 1350
unit radii. Phantom counts every T nearby whether stepping or not.
Near chooses closest CT to any T, source closest CT to any emitting T
at pause (falls back to nearest opponent if no T steps). Neither is
evidence of communication or audibility. No hidden enemy features in base/own.

Personal reports occupy anonymous 125 ms bins in ages 0..63 ticks;
remove bins with a potential teammate step. Own emissions are excluded.
The coarse estimates match Quince exactly. Previous uses 64..127 ticks,
peer cycles across CTs. Heard requires any team report within a second.
First takes earliest heard in each round. Unseen is full team health and
no sampled outgoing sight at the last three half-second samples. Other
requires that CT nearest any T lacks a report. Take is first HP victim.
Hold requires Give and a CT man advantage at both +320 and +448.
Pick, map, matched, choice and Brier value/reference report totals.
Gain is always per opportunity, positive for better accuracy or lower
loss. Matched residual subtracts geometry predictions. Model matches
by nearest-rival distances within 150 and predicted risks within .015.
Matched pace limits speed difference to .3 of 125 and matches armed.

Instant and fast are simulated range reports every eighth tick from
any T or only those moving at least 130 units/s. Speed adds these two
to geometry and plus appends anonymous reports. Timed interpolates
both parties at message tick, jitter rotates each message 32 ticks
within the same second, preserving emitter and count. Prefix g_ adds
a test to geometry. Own on Choice uses conditional softmax, fitted
only on training clocks with identified first dealers. Shared adds
coincidence and relative friendly spacing. Direction is a spectator
diagnostic using four approximate quadrants at message time. Choice
is evaluated unconditionally, conditional is natural log loss on
identified first dealers only. Neither predicts an absolute chance.

Jump estimates the local linear discontinuity at radius Name within
band Ref. First message from each T at ages 32..63, heading error to
frozen source 1..8 ticks before vs 24..31 after, positive toward.
Earlier is pretrend during the preceding 32 ticks. Progress is the change
in range to the source, positive toward. Accel differences progress against prior motion.
Jump and raw coefficients use separate slopes on each side. Value and
reference are unadjusted means inside and outside. Raw and earlier
omit covariates. Jump adjusts initial alignment, recent pace, turns,
height gap, age and map. Intervals use a series-clustered sandwich,
not the bootstrap used elsewhere. Pair compares one CT on each side
per emission, minimizing a composite of heading, pace, prior turn and
separation in distance. Similar limits cost to 1.25. New excludes
other recent pulses or concurrent friendly masking. Opened relaxes
silence, previously_quiet requires no team shots at ages 32..63 and
shot scores personal fire at ages 0..31. All these tests condition on
surviving 5v5 without a plant through the pause. Report is an estimated
range indicator, not actual perception. No causal interpretation.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from history16 import OUT, development
from quinceview16 import build, rows
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def prep(d, h):
    t, y = rows(d, h)
    ct = t["side"] == 1
    t = {key: val[ct] for key, val in t.items()}
    y = {key: val[ct] for key, val in y.items()}
    build(d, h, t)
    audio(d, h, t)
    return t, y


def audio(d, h, t):
    r = t["r"]
    raw = np.vstack(
        [np.load(OUT / "tideview_local" / f"{a}_{b}.npz")["rows"] for a, b in d.groupby(["series", "demo"]).indices]
    )
    assert np.all(raw[:, 3] == 1100)
    look = np.full(len(h), -1)
    look[r] = np.arange(len(r))
    raw = raw[look[raw[:, 0].astype(int)] >= 0]
    k, j, a = raw[:, :3].T.astype(int)
    g = look[k]
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]

    def interpolate(data, period):
        frame = -1 - a // period
        w = (a % period)[:, None, None].astype("f") / period
        return data[g, frame, :, :3] * (1 - w) + data[g, frame - 1, :, :3] * w

    def radius(z):
        return norm(z[:, 5:] - raw[:, None, 4:])

    coarse = interpolate(h[r], 32)
    fine = interpolate(poses, 8)
    delta = radius(fine)
    coarse_dist = radius(coarse)
    shift = norm(coarse[:, 5:] - coarse[np.arange(len(g)), (j + 1) % 5, None])

    def bins(dist, rad):
        u, i = np.where((dist <= rad) & (j[:, None] != np.arange(5, 10)))
        inside = np.zeros((2, len(r), 5, 16), bool)
        inside[j[u] // 5, g[u], i, a[u] // 8] = True
        opponent, friend = inside
        return (opponent & ~friend).reshape(len(r), 5, 4, 4), friend

    bits, ally = bins(coarse_dist, 1100)
    t.update(bits_step=bits, ally=ally, pose=poses, emission=(g, j, a, raw[:, 4:], delta))
    for name, dist, rad in [
        ("shift", np.where(j[:, None] < 5, shift, coarse_dist), 1100),
        ("short", coarse_dist, 850),
        ("long", coarse_dist, 1350),
        ("fine", delta, 1100),
    ]:
        t[name] = bins(dist, rad)[0]
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        ix = np.full((len(h), 10), -1)
        ix[z["r"], z["j"]] = np.arange(len(z["r"]))
        np.testing.assert_array_equal(bits, z["bits"][ix[r, 5:]])


def geometry(t):
    x = t["pose"]
    prior = x[:, [8, 12, 16]]
    diff = prior[:, :, None, :5, :3] - prior[:, :, 5:, None, :3]
    gap = norm(diff)
    d = gap[:, -1]
    close = (gap[:, 0] - d) / 250
    motion = prior[:, 2, :5, :3] - prior[:, 1, :5, :3]
    pace = norm(motion)[:, None, :] / 125
    yaw = np.rad2deg(np.arctan2(diff[:, -1, :, :, 1], diff[:, -1, :, :, 0]))
    own = abs(wrap(yaw - prior[:, 2, 5:, None, 3]))
    their = abs(wrap(yaw + 180 - prior[:, 2, None, :5, 3]))
    order = d.argmin(2)
    with np.load(OUT / "pastview-local.npz") as z:
        possible = z["possible"][t["r"], -1]
        inbound = possible[:, :5, 5:].transpose(0, 2, 1)
        outbound = possible[:, 5:, :5]
    proximity = np.exp(-d / 750)
    joint = (motion[:, None] * diff[:, -1]).sum(-1) / d.clip(1) / 125
    broad = np.broadcast_to(pace, d.shape)
    features = [
        d / 1000,
        proximity,
        d < 550,
        d < 850,
        d < 1100,
        d < 1350,
        abs(diff[:, -1, :, :, 2]) / 200,
        close,
        (gap[:, 1] - d) / 125,
        broad,
        joint,
        own / 90,
        their / 90,
        np.exp(-own / 15),
        np.exp(-their / 15),
        inbound,
        outbound,
    ]
    nearest = np.stack([np.take_along_axis(v, order[:, :, None], axis=2)[:, :, 0] for v in features], -1)
    crowd = np.stack([(v * proximity).sum(2) for v in features[1:]], -1)
    t["nearest"] = d.min(2)
    t["phantom"] = (gap[:, [2, 1]] <= 1100).sum(-1).transpose(0, 2, 1)
    g, j, a, _, _ = t["emission"]
    emit = np.zeros((len(d), 5), bool)
    valid = (j < 5) & (a < 64)
    emit[g[valid], j[valid]] = True
    t["emitting"] = np.where(emit[:, None, :], d, np.inf).min(2)
    t["emitting"] = np.where(np.isfinite(t["emitting"]), t["emitting"], t["nearest"])
    return nearest, crowd


def proxy(t):
    # Anonymous pulse occupancy if every fast-moving enemy emitted at
    # 8 Hz and no other enemy did. Actual friendly pulse censor retained.
    pose = t["pose"][:, 8:]
    xyz = pose[:, :, :, :3]
    gap = norm(xyz[:, 1:, 5:, None] - xyz[:, 1:, None, :5])
    speed = norm(np.diff(xyz[:, :, :5, :2], axis=1)) * 8
    ally = t["ally"][:, :, :8]

    def simulated(occupied):
        mask = occupied.transpose(0, 2, 1)[:, :, ::-1] & ~ally
        return mask.reshape(len(mask), 5, 2, 4)

    t["instant"] = simulated((gap <= 1100).any(-1))
    t["fast"] = simulated(((gap <= 1100) & (speed[:, :, None, :] >= 130)).any(-1))
    # Shift each T emission +/-32 ticks within the last second,
    # recomputing listener and emitter positions at the shifted times.
    g, j, a, _, _ = t["emission"]
    val = (j < 5) & (a < 64)
    g, j, a = g[val], j[val], a[val]

    def expected(age):
        k = 8 - age // 8
        w = (age % 8)[:, None, None] / 8
        pos = xyz[g, k] * (1 - w) + xyz[g, k - 1] * w
        dist = norm(pos[:, 5:] - pos[np.arange(len(k)), j, None])
        u, i = np.where(dist <= 1100)
        out = np.zeros(ally.shape, bool)
        out[g[u], i, age[u] // 8] = True
        return (out & ~ally).reshape(len(out), 5, 2, 4)

    t["timed"] = expected(a)
    t["jitter"] = expected((a + 32) % 64)


def model(d, t, y):
    r = t["r"]
    state = t["state"]
    n = len(r)
    pulse = t["bits_step"]
    count = pulse[:, :, :2].sum(3)
    t["heard"] = count.sum((1, 2)) > 0
    t["actor"] = count.sum(2) > 0
    base = np.stack(
        [
            state[:, :, 5] / 100,
            state[:, :, 7] / 5000,
            state[:, :, 11],
            t["armed"],
            t["visible"],
            t["injured"],
            t["gun"],
            t["latest"],
            t["quiet_history"] / 10,
            t["ally"][:, :, :8].sum(2) / 4,
        ],
        -1,
    )
    group = np.c_[np.ones(n) * 4, count.sum(1) / 5, t["heard"], d.seconds.to_numpy()[r] / 100]

    def cues(bits):
        total = bits[:, :, :2].sum(3)
        return np.concatenate([total, total > 0, total >= 2], axis=2)

    nearest, crowd = geometry(t)
    proxy(t)
    blocks = dict(
        base=np.concatenate([np.repeat(group[:, None], 5, axis=1), base, t["motion"], t["previous"]], -1),
        own=cues(pulse),
        previous=cues(pulse[:, :, 2:]),
        peer=cues(np.roll(pulse, 1, 1)),
        reaction=t["motion"] * pulse[:, :, 1].any(2)[:, :, None],
        nearest=nearest,
        crowd=crowd,
        phantom=t["phantom"],
    )
    for key in ["fine", "shift", "short", "long", "instant", "fast", "timed", "jitter"]:
        blocks[key] = cues(t[key])
    begin = 0
    cols = {}
    for key, b in blocks.items():
        cols[key] = np.arange(begin, begin + b.shape[2])
        begin += b.shape[2]
    forms = {"base": cols["base"]}
    for key in ["own", "previous", "peer", "nearest", "phantom"]:
        forms[key] = np.r_[cols["base"], cols[key]]
    forms["reaction"] = np.r_[forms["own"], cols["reaction"]]
    forms["geometry"] = np.r_[forms["nearest"], cols["crowd"]]
    forms["report"] = np.r_[forms["geometry"], cols["own"]]
    for key in ["fine", "shift", "short", "long", "previous", "peer", "instant", "fast", "timed", "jitter"]:
        forms["g_" + key] = np.r_[forms["geometry"], cols[key]]
    for key in ["instant", "fast", "timed", "jitter"]:
        forms[key] = np.r_[cols["base"], cols[key]]
    forms["speed"] = np.r_[forms["geometry"], cols["instant"], cols["fast"]]
    forms["plus"] = np.r_[forms["speed"], cols["own"]]
    matrix = np.concatenate(list(blocks.values()), 2).reshape(n * 5, -1).astype(float) / 2
    hit = (t["dealer"][:, None] == t["team"]) & y["give"][:, None]
    taken = (t["victim"][:, None] == t["team"]) & y["take"][:, None]
    label = dict(give=hit, take=taken, hold=hit & y["hold"][:, None])
    pred = fit(d, np.repeat(r, 5), matrix, np.stack(list(label.values()), -1).reshape(n * 5, -1), forms)
    return label, {key: v.reshape(n, 5, -1) for key, v in pred.items()}


def score(d, t, label, p, out):
    r = t["r"]
    near = t["nearest"].argmin(1)
    clash = ~t["actor"][np.arange(len(r)), near]
    heard = t["heard"]
    first = np.zeros(len(r), bool)
    ix = np.flatnonzero(heard)
    first[ix[np.unique(t["seq"][ix], return_index=True)[1]]] = True
    scopes = dict(
        heard=heard,
        all=r >= 0,
        first=first,
        unseen=heard & t["fresh"],
        other=heard & clash,
        no_gun=heard & ~(t["gun"] | t["latest"]).any(1),
    )
    for k, (task, actual) in enumerate(label.items()):
        names = {key: v[:, :, k] for key, v in p.items()}
        losses = {key: ((v - actual) ** 2).sum(1) for key, v in names.items()}
        names.update(near=-t["nearest"], source=-t["emitting"], count=t["bits_step"][:, :, :2].sum((2, 3)))
        hits = {}
        for key, v in names.items():
            top = v == v.max(1, keepdims=True)
            hits[key] = (top * actual).sum(1) / top.sum(1)
        for scope, mask in scopes.items():
            if task != "give" and scope != "heard":
                continue
            ci = bootstrap(d, r[mask])
            for name, ref in [
                ("report", "geometry"),
                ("own", "base"),
                ("report", "own"),
                ("geometry", "own"),
                ("report", "g_shift"),
                ("report", "g_previous"),
                ("report", "g_peer"),
                ("report", "g_short"),
                ("report", "g_long"),
                ("g_fine", "report"),
                ("own", "peer"),
                ("own", "previous"),
                ("reaction", "own"),
                ("own", "near"),
                ("own", "source"),
                ("own", "count"),
                ("own", "phantom"),
                ("own", "nearest"),
                ("own", "fast"),
                ("own", "instant"),
                ("timed", "jitter"),
                ("g_timed", "g_jitter"),
                ("plus", "speed"),
            ]:
                if (scope != "heard" or task != "give") and (name, ref) not in [
                    ("report", "geometry"),
                    ("own", "base"),
                    ("geometry", "own"),
                    ("own", "near"),
                    ("own", "source"),
                ]:
                    continue
                for kind, vals, sign in [("pick", hits, 1), ("brier", losses, -1)]:
                    if ref not in vals:
                        continue
                    a, b = vals[name][mask], vals[ref][mask]
                    out.append(
                        dict(
                            test=kind,
                            scope=scope,
                            task=task,
                            name=name,
                            ref=ref,
                            n=mask.sum(),
                            possible=actual[mask].sum(),
                            value=a.sum(),
                            reference=b.sum(),
                            **ci(sign * (a - b)),
                        )
                    )
        if task == "give":
            for mapname in sorted(set(d["map"].iloc[r])):
                mask = (d["map"].to_numpy()[r] == mapname) & heard
                for name, ref in [("report", "geometry"), ("own", "base")]:
                    a, b = hits[name][mask], hits[ref][mask]
                    out.append(
                        dict(
                            test="map",
                            scope=mapname,
                            task=task,
                            name=name,
                            ref=ref,
                            n=mask.sum(),
                            possible=actual[mask].sum(),
                            value=a.sum(),
                            reference=b.sum(),
                            gain=(a - b).mean(),
                        )
                    )


def boundary(d, t, label, out):
    # First emitted step of each T in [32,63] ticks before pause.
    # No distance-based selection before matching or threshold tests.
    g, j, a, xyz, delta = t["emission"]
    quiet_t = (j < 5) & (a >= 32) & (a < 64)
    pool = np.flatnonzero(quiet_t)
    ix = pool[np.argsort(-a[pool], kind="stable")]
    chosen = ix[np.unique(g[ix] * 10 + j[ix], return_index=True)[1]]
    z, i = np.where((delta[chosen] >= 500) & (delta[chosen] <= 1700))
    e = chosen[z]
    dist = delta[e, i]
    row = g[e]
    slot = i + 5
    age = a[e]
    # Strictly preceding sample 1..8 ticks before, and 24..31 after.
    frame = 15 - age // 8
    pose = t["pose"]
    current = pose[row, frame, slot]
    prev = pose[row, frame - 4, slot]
    ahead = pose[row, frame + 4, slot]
    source = xyz[e] - current[:, :3]
    target = np.rad2deg(np.arctan2(source[:, 1], source[:, 0]))

    def error(x):
        return np.abs(wrap(target - x[:, 3]))

    initial = error(current)
    pre = error(prev) - initial
    turn = initial - error(ahead)
    pace = norm(current[:, :2] - prev[:, :2])
    rush = norm(current[:, :2] - ahead[:, :2])
    prior = abs(wrap(current[:, 3] - prev[:, 3]))
    turn_abs = abs(wrap(current[:, 3] - ahead[:, 3]))
    move = norm(source) - norm(xyz[e] - ahead[:, :3])
    pre_move = norm(xyz[e] - prev[:, :3]) - norm(source)
    same = t["ally"][row, i, age // 8]
    b = t["bits_step"].reshape(len(t["r"]), 5, -1)[row, i]
    earlier = ((np.arange(16) > age[:, None] // 8) & (np.arange(16) <= age[:, None] // 8 + 4) & b).any(1)
    clear = ~earlier & ~same
    report = b[np.arange(len(i)), age // 8]
    seq = t["r"][row]
    arena = pd.get_dummies(d["map"].iloc[seq], dtype=float, drop_first=True).to_numpy()
    control = np.c_[
        age / 64,
        initial / 90,
        (initial / 90) ** 2,
        initial < 15,
        initial < 45,
        pace / 125,
        pace < 8,
        pre / 90,
        prior / 90,
        abs(source[:, 2]) / 200,
        arena,
    ]
    outcomes = dict(
        toward=turn,
        turn20=turn > 20,
        turn_abs=turn_abs > 20,
        fast=rush > 60,
        progress=move,
        earlier=pre,
        accel=move - pre_move,
        pre_move=pre_move,
        report=report,
    )
    outcomes.update({k: v[row, i] for k, v in label.items()})

    def regress(mask, radius, band, scope, matched=True):
        u = np.flatnonzero(mask & (abs(dist - radius) <= band))
        if len(u) < 80:
            return
        step = dist[u] <= radius
        x = (dist[u] - radius) / band
        basis = np.c_[step, np.ones(len(u)), x, x * step]
        if matched:
            basis = np.c_[basis, control[u]]
        group = pd.factorize(d.series.iloc[seq[u]])[0]
        m = group.max() + 1
        items = list(outcomes)
        # For a preceding trend placebo omit additional covariates.
        for key in items:
            if (radius != 1100 or band != 150 or not matched) and key not in ["toward", "report", "earlier"]:
                continue
            v = outcomes[key][u].astype(float)
            design = basis if key != "earlier" else basis[:, :4]
            weights = np.linalg.pinv(design)
            beta = weights @ v
            residual = v - design @ beta
            influence = np.bincount(group, weights[0] * residual)
            se = np.sqrt((influence**2).sum() * m / (m - 1))
            out.append(
                dict(
                    test="jump" if matched else "raw",
                    scope=scope,
                    task=key,
                    name=radius,
                    ref=band,
                    n=len(u),
                    possible=step.sum(),
                    value=v[step].mean(),
                    reference=v[~step].mean(),
                    gain=beta[0],
                    low=beta[0] - 1.96 * se,
                    high=beta[0] + 1.96 * se,
                    series=m,
                )
            )

    if "shot" in label:
        for key, mask in {
            "opened": i >= 0,
            "previously_quiet": t["prior"][row],
            "previously_new": t["prior"][row] & clear,
        }.items():
            for radius in [850, 1100, 1350]:
                regress(mask, radius, 150, key)
        return
    for scope, mask in dict(
        all=i >= 0, new=clear, unseen=clear & t["fresh"][row], angle=clear & (initial > 20) & (initial < 145)
    ).items():
        for radius in [850, 1100, 1350]:
            regress(mask, radius, 150, scope)
        regress(mask, 1100, 75, scope)
        regress(mask, 1100, 150, scope, False)
    # At most one pair per emitter and pause. Match movement at pre-pulse.
    # One inside and one outside the same radius for that emission.
    pos = np.full((len(chosen), 5), -1)
    pos[z, i] = np.arange(len(i))
    for radius in [850, 1100, 1350]:
        for bandwidth in [150, 350]:
            eligible = (pos >= 0) & (abs(dist[pos] - radius) <= bandwidth)
            inside = eligible & (dist[pos] <= radius)
            outside = eligible & ~inside
            q, left_slot, w = np.where(inside[:, :, None] & outside[:, None, :])
            left = pos[q, left_slot]
            right = pos[q, w]
            cost = (
                abs(initial[left] - initial[right]) / 60
                + abs(pace[left] - pace[right]) / 100
                + abs(prior[left] - prior[right]) / 90
                + abs(dist[left] - dist[right]) / 500
            )
            order = np.argsort(cost, kind="stable")
            keep = order[np.unique(q[order], return_index=True)[1]]
            for key, filtering in dict(all=cost[keep] >= 0, similar=cost[keep] < 1.25).items():
                s = keep[filtering]
                if len(s) < 20:
                    continue
                ci = bootstrap(d, seq[left[s]])
                for task, v in outcomes.items():
                    if task not in ["toward", "turn20", "earlier", "progress", "accel", "pre_move", "report"]:
                        continue
                    one, two = v[left[s]].astype(float), v[right[s]].astype(float)
                    out.append(
                        dict(
                            test="pair",
                            scope=key,
                            task=task,
                            name=radius,
                            ref=bandwidth,
                            n=len(s),
                            value=one.mean(),
                            reference=two.mean(),
                            **ci(one - two),
                        )
                    )


def conditional(d, t, label, p, out):
    """Train only on known first dealers. Score all eligible pauses."""
    from exactbridge16 import partners
    from scipy.optimize import minimize
    from scipy.special import softmax

    r = t["r"]
    state = t["state"]
    cue = t["bits_step"].reshape(len(r), 5, 16)
    poses = t["pose"][:, :, -5:, :]
    now = poses[:, -1]
    prev = poses[:, -5]
    delta = now[:, :, None, :3] - now[:, None, :, :3]
    axis = delta / norm(delta).clip(1)[:, :, :, None]
    facing = np.deg2rad(now[:, :, 3])
    gaze = np.stack([np.cos(facing), np.sin(facing)], -1)
    away = (gaze[:, :, None] * axis[:, :, :, :2]).sum(-1)
    drift = ((now[:, :, :2] - prev[:, :, :2])[:, :, None] * axis[:, :, :, :2]).sum(-1) / 125
    support = np.exp(-norm(delta) / 600) * (1 - np.eye(5))
    group = np.stack(
        [
            support.sum(-1),
            support.max(-1),
            (support * away).sum(-1),
            (support * drift).sum(-1),
            (support * away.transpose(0, 2, 1)).sum(-1),
        ],
        axis=2,
    )
    base = np.stack(
        [
            state[:, :, 5] / 100,
            state[:, :, 7] / 5000,
            state[:, :, 11],
            t["armed"],
            t["visible"],
            t["injured"],
            t["gun"],
            t["latest"],
            t["quiet_history"] / 10,
            t["ally"][:, :, :8].sum(2) / 4,
        ],
        -1,
    )

    def reports(v):
        count = v.reshape(len(r), 5, 2, 4).sum(3)
        return np.concatenate([count / 2, count > 0, count >= 2], 2)

    def collective(v):
        total = v.sum(2)
        alone = v & (v.sum(1, keepdims=True) == 1)
        more = total[:, :, None] > total[:, None, :]
        quiet = more * support
        common = ((v[:, :, None, :] & v[:, None, :, :]).sum(-1) * support).sum(-1)
        return np.stack(
            [
                alone.sum(2) / 2,
                common / 3,
                quiet.sum(-1),
                (quiet * away).sum(-1),
                (quiet * drift).sum(-1),
                np.where(v, np.arange(8), 8).min(2) / 8,
                (total > 0) & (total == total.max(1, keepdims=True)),
                (((total[:, :, None] - total[:, None, :]) / 4) * support).sum(-1),
            ],
            -1,
        )

    def bearing():
        # Diagnostic optimistic direction proxy at emission time. Never
        # exposed in personal baseline or shared report-only model.
        g, j, a, xyz, dist = t["emission"]
        u, i = np.where((j[:, None] < 5) & (a[:, None] < 64) & (dist <= 1100))
        n = g[u]
        period = a[u] // 8
        valid = ~t["ally"][n, i, period]
        n, u, i, period = n[valid], u[valid], i[valid], period[valid]
        diff = xyz[u, :2] - poses[n, 15 - period, i, :2]
        yaw = wrap(np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0])) - poses[n, 15 - period, i, 3])
        sector = (np.floor((yaw + 45) / 90).astype(int)) % 4
        bins = np.zeros((len(r), 5, 4, 8), bool)
        bins[n, i, sector, period] = True
        return bins.sum(-1) / 2

    human = np.concatenate([base, t["motion"][:, :, :9], t["previous"][:, :, :9], group], 2)
    own = np.concatenate([human, reports(cue[:, :, :8])], 2)
    full = np.concatenate([own, collective(cue[:, :, :8])], 2)
    other = np.roll(cue[:, :, :8], 1, axis=1)
    systems = dict(
        friendly=human,
        own=own,
        shared=full,
        peer=np.concatenate([human, reports(other), collective(other)], 2),
        stale=np.concatenate([human, reports(cue[:, :, 8:]), collective(cue[:, :, 8:])], 2),
        direction=np.concatenate([full, bearing()], 2),
    )
    y = label["give"]
    select = y.any(1)
    designs = {key: v.astype(float) for key, v in systems.items()}
    score = {key: np.zeros_like(y, float) for key in designs}
    for train, test in partners(d, r, 0, "both", True):
        use = train & select
        assert use.sum() > 50
        truth = y[use].astype(float)
        for key, design in designs.items():
            train_x = design[use].copy().reshape(len(truth) * 5, -1)

            def objective(w, table=train_x, goal=truth):
                raw = (table @ w).reshape(-1, 5)
                prob = softmax(raw, axis=1)
                loss = -np.log(prob[goal.astype(bool)]).sum() + 8 * w @ w
                grad = table.T @ (prob - goal).ravel() + 16 * w
                return loss, grad

            fit_result = minimize(objective, np.zeros(train_x.shape[1]), jac=True, method="L-BFGS-B")
            assert fit_result.success
            score[key][test] = softmax(design[test] @ fit_result.x, axis=1)
    score["ridge"] = p["own"][:, :, 0]
    for key, v in score.items():
        if key != "ridge":
            np.testing.assert_allclose(v.sum(1), 1)

    def pick(v):
        top = v == v.max(1, keepdims=True)
        return (top * y).sum(1) / top.sum(1)

    metrics = {key: pick(v) for key, v in score.items()}
    pool = t["heard"]
    eligible = np.flatnonzero(pool)
    first = np.zeros(len(r), bool)
    first[eligible[np.unique(t["seq"][eligible], return_index=True)[1]]] = True
    for scope, m in dict(heard=pool, first=first, unseen=pool & t["fresh"], all=r >= 0).items():
        ci = bootstrap(d, r[m])
        for key, ref in [
            ("own", "friendly"),
            ("shared", "own"),
            ("shared", "peer"),
            ("shared", "stale"),
            ("shared", "ridge"),
            ("direction", "shared"),
        ]:
            a, b = metrics[key][m], metrics[ref][m]
            out.append(
                dict(
                    test="choice",
                    scope=scope,
                    task="give",
                    name=key,
                    ref=ref,
                    n=m.sum(),
                    possible=select[m].sum(),
                    value=a.sum(),
                    reference=b.sum(),
                    **ci(a - b),
                )
            )
            if ref == "ridge":
                continue
            good = m & select
            err = -np.log(score[key][good][y[good]])
            prev = -np.log(score[ref][good][y[good]])
            out.append(
                dict(
                    test="conditional",
                    scope=scope,
                    task="give",
                    name=key,
                    ref=ref,
                    n=len(err),
                    value=err.mean(),
                    reference=prev.mean(),
                    **bootstrap(d, r[good])(prev - err),
                )
            )


def matches(d, t, label, p, out):
    # Same clock, contrast hearing with no hearing without choosing
    # contacts from outcomes. All geometry gates are retrospective.
    r, left_id, b = np.where(t["actor"][:, :, None] & ~t["actor"][:, None, :])
    dist = t["nearest"]
    rawgap = dist[r, left_id] - dist[r, b]
    nearest = abs(rawgap)

    def diff(x):
        return abs(x[r, left_id] - x[r, b])

    pace = diff(t["motion"][:, :, 0])
    aim = diff(t["motion"][:, :, 5])
    armed = diff(t["armed"].astype(int))
    friendly = pace + aim + armed
    # Fix by proximity, by pace and by strength of forecast without
    # personal step pulses, retaining team step totals.
    filtered = t["fresh"][r] & ~t["latest"][r].any(1) & ~t["gun"][r].any(1)
    weight = diff(p["geometry"][:, :, 0])
    all_rows = np.ones(len(r), bool)
    selectors = {
        "pace": (all_rows, friendly),
        "distance": (all_rows, nearest),
        "within150": (nearest <= 150, friendly),
        "within75": (nearest <= 75, friendly),
        "matched": ((nearest <= 150) & (pace < 0.3) & (armed == 0), aim + nearest / 150),
        "model": ((nearest <= 150) & (weight < 0.015), weight + friendly / 100),
        "unseen": ((nearest <= 150) & filtered, friendly),
        "farther": (rawgap > 0, nearest),
        "closer": (rawgap < 0, nearest),
    }
    metrics = dict(
        give=label["give"],
        take=label["take"],
        hold=label["hold"],
        residual=label["give"] - p["geometry"][:, :, 0],
        distance=dist,
    )
    for key, (valid, rank) in selectors.items():
        ix = np.flatnonzero(valid)
        order = ix[np.argsort(rank[ix], kind="stable")]
        ids = order[np.unique(r[order], return_index=True)[1]]
        if len(ids) < 25:
            continue
        ci = bootstrap(d, t["r"][r[ids]])
        for task, v in metrics.items():
            one = v[r[ids], left_id[ids]].astype(float)
            two = v[r[ids], b[ids]].astype(float)
            out.append(
                dict(
                    test="matched",
                    scope=key,
                    task=task,
                    name="report",
                    ref="none",
                    n=len(one),
                    value=one.sum(),
                    reference=two.sum(),
                    **ci(one - two),
                )
            )


def run():
    d, h = development()[:2]
    t, y = prep(d, h)
    label, p = model(d, t, y)
    out = []
    score(d, t, label, p, out)
    boundary(d, t, label, out)
    conditional(d, t, label, p, out)
    matches(d, t, label, p, out)
    # Relax silence through pause to check post-cue selection. Still
    # conditioned on all five survivors and no plant through that pause.
    r = np.flatnonzero((h[:, -1, :, 5] > 0).all(1) & ~h[:, -1, :, 13].any(1))
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, 5:]
    wide = dict(r=r, prior=~fire[:, 0].any(1))
    audio(d, h, wide)
    boundary(d, wide, dict(shot=fire[:, 1] > 0), out)
    pd.DataFrame(out).to_csv(OUT / "redbudview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

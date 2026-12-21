"""Preplant behavior and potential step cues in development replays.

Every living player, all ten slots eligible. Same unfiltered anonymous
and friendly step proxy as tideview16.raw plus motion, gear, potential
sight, received damage, personal and teammate fire, quarter-second
trends and ally activity. Base includes both presence bits in coarse
half-second bins. A finer cue is step activity not accounted for by
a friendly step in that 125 ms bin. Current covers ages 0..31 ticks.
Total adds counts of receivers and excess activity across living
teammates, including self. Solo adds own exposure to base. Actual adds
own finer cues to total, Wrong substitutes a cyclic living teammate
with the same team totals. Lag shifts own cues back one second.
All estimates assume team telemetry. No enemy coordinates or identities
enter predictors. Potential audibility cannot establish who heard what.
No communication, intention or causal effect is inferred.

Future behavior comes from direct demo sampling. One missing +32 tick
frame (nine live players) uses +31, checked against the death roster.
Turn means >=30 degrees yaw displacement after 32 ticks while surviving.
Fast turn uses +16. Brake requires travel >=70 horizontal units in the
last half second followed by <30 while surviving the next half second.
Fit brake separately on eligible movers. Death or round end before
a sampled endpoint counts as failure. Fire means a firearm discharge
in ticks 1..64, early_fire uses 1..32. Join and pivot require observer
plus at least one ally firing or turning respectively within the same
interval, no assumption of a shared target. Death and safe use 128
ticks. Safe excludes death or incoming opposing firearm HP loss.
Early endings without damage or death remain safe.

Grouped ridge refits hold out both test teams, event and map. Positive
Brier gain favors the named model. Pointwise bootstrap intervals hold
fits fixed and resample series. Quiet means no HP decline, no firing
or sampled own sight of opponents within one second. Paired contrasts
compare quiet observers with current excess activity to quiet peers
without, weighting team-clocks equally. Residual subtracts the predicted
gap. Steady in those comparisons means <=10 degrees net rotation,
ready item and no estimated residual flash. Clean adds no own steps.

Spectator rows only. Never supplied to a model or a player. Quantize
a single lateral pulse in the newest unmatched bin by its side relative
to gaze half a second before cutoff. Compare turns of 20..150 degrees
toward vs mirrored direction. Prior and during are successive half
seconds ending at cutoff. Next16 and next32 run from cutoff and later32
covers ticks 32..64. Fresh requires a quiet player and no excess pulses
in the 1.5 seconds preceding the current half second. Fixed requires
stable yaw in each previous half and a ready item, unflashed.

Spectator_matched is a separate angle control using the nearest live
45..135 degree opponent within 1100 at cutoff. Compare a nearby step
from that opponent with current excess versus no step by that opponent
and no current excess. Require quiet, ready, unflashed observers with
no previous 1.5s excess. Match without replacement by demo, side, flank
sign and nearby state. Rate and other are net turns toward minus away.
Range and speed rows report units and half-second horizontal distances.
Stable limits each prior half to <=10 degrees of rotation. Clean excludes
any recent gunfire or teammate sight of opponents. Trimmed adds limits
on displacement differences (25 observer, 10 opponent), range (250)
and angle (30 degrees) to stable. Trim_clean applies both restrictions.
Residual geometric and timing confounding is expected.
"""

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development
from rotateroute16 import bootstrap
from tideview16 import covariates, targets


def scan(path, name, d, h):
    key = name.replace("/", "_") + ".npz"
    file = OUT / "bayview_local" / key
    if file.exists():
        with np.load(file) as z:
            np.testing.assert_array_equal(z["r"], d.index)
            return z["x"], z["valid"]
    bounds = np.load(OUT / "smokecenters_local" / key)["rounds"]
    begin, end = bounds[d["round"].to_numpy() - 1].T
    tick = begin + 64 * d.seconds.to_numpy()
    clocks = tick[:, None] + np.array([0, 16, 32, 64])
    valid = clocks <= end[:, None]
    fields = ["X", "Y", "Z", "yaw", "health"]
    raw = DemoParser(str(path)).parse_ticks(
        ["team_num", *fields], ticks=np.unique(np.r_[begin, clocks[valid]]).tolist()
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    x = np.zeros((len(d), 4, 10, len(fields)), dtype="f")
    for start in np.unique(begin):
        roster = raw.loc[start]
        ids = [j for team in (2, 3) for j in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])]
        assert len(ids) == 10
        ids_r = np.flatnonzero(begin == start)
        selected = clocks[ids_r]
        tab = raw.reindex(pd.MultiIndex.from_product([selected.ravel(), ids]))
        x[ids_r] = tab[fields].fillna(0).to_numpy().reshape(len(ids_r), 4, 10, -1)
    np.testing.assert_array_equal(x[:, 0, :, 4], h[d.index, -1, :, 5])
    x[~valid] = 0
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x=x[:, 1:], valid=valid[:, 1:], r=d.index.to_numpy())
    tmp.replace(file)
    return x[:, 1:], valid[:, 1:]


def future(d, h):
    (OUT / "bayview_local").mkdir(exist_ok=True)
    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    names = d.series.astype(str) + "/" + d.demo
    groups = d.iloc[pre].groupby(names.iloc[pre]).indices
    done = set()
    x = np.zeros((len(pre), 3, 10, 5), dtype="f")
    valid = np.zeros((len(pre), 3), bool)
    for path, name in sources():
        if name not in groups:
            continue
        assert name not in done
        ix = groups[name]
        x[ix], valid[ix] = scan(path, name, d.iloc[pre[ix]], h)
        missing = ix[(x[ix, 1, :, 4] == 0).all(1) & valid[ix, 1]]
        if len(missing):
            # One missing whole-frame endpoint, replaced by the prior tick.
            anchor = pre[missing]
            bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
            start = bounds[d.iloc[anchor]["round"].to_numpy() - 1, 0]
            ticks = start + 64 * d.seconds.to_numpy()[anchor] + 31
            raw = DemoParser(str(path)).parse_ticks(
                ["X", "Y", "Z", "yaw", "health", "team_num"], ticks=np.unique(np.r_[start, ticks, ticks + 1]).tolist()
            )
            assert not np.isin(ticks + 1, raw.tick).any()
            raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
            for n, f, g in zip(missing, start, ticks, strict=True):
                roster = raw.loc[f]
                ids = [
                    j for team in (2, 3) for j in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])
                ]
                x[n, 1] = raw.loc[g].loc[ids, ["X", "Y", "Z", "yaw", "health"]].to_numpy()
        done.add(name)
        if len(done) % 10 == 0:
            print("future", len(done), flush=True)
    assert done == set(groups)
    return x, valid


def wrap(a):
    return (a + 180) % 360 - 180


def matrix(d, h, t, legacy, cols):
    from gapfresh16 import rotate
    from tideview16 import check, collect, pool, render

    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    live = h[pre, -1, :, 5] > 0
    s, slot = np.where(live)
    r, i = t["r"], t["i"]
    np.testing.assert_array_equal(r, pre[s])
    np.testing.assert_array_equal(i, slot)
    rows, last, _ = check(collect(d), d, pre)
    any_cue, friend, _ = render(h, pre, rows, last)
    bits = (pool(any_cue) & ~pool(friend)).reshape(len(r), 16)
    active = bits.reshape(len(r), 4, 4).any(2)
    np.testing.assert_array_equal(active[:, :2].any(1), t["full"])
    peer = rotate(live)[s, i]
    ix = np.full_like(live, -1, dtype=int)
    ix[s, i] = np.arange(len(r))
    alt = ix[s, peer]
    assert (alt >= 0).all()
    age = np.where(bits.any(1), bits.argmax(1), 16)
    step = active[:, 0]
    t.update(fresh=step & ~active[:, 1:].any(1), step_now=step, step_past=active[:, 1], age=age)
    # Extra trend controls: prior two quarter-second velocities, yaw,
    # in which the last burst could have already elicited a reaction.
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -9::2, i]
    assert (pose[..., 5] > 0).all()
    u = np.linalg.norm(np.diff(pose[:, :, :2], axis=1), axis=2) / 62.5
    yaw = wrap(np.diff(pose[:, :, 3], axis=1))
    rate = np.abs(yaw) / 45
    rate2 = abs(wrap(pose[:, -1, 3] - pose[:, 0, 3]))
    speed = np.linalg.norm(pose[:, -1, :2] - pose[:, 0, :2], axis=1)
    t.update(runner=speed >= 70, steady=rate2 <= 10, prior_turn=rate2 >= 30)
    trend = np.c_[
        u,
        rate,
        np.diff(u, axis=1),
        np.diff(rate, axis=1),
        np.max(rate, axis=1),
        u[:, -1] < 0.25,
        rate[:, -1] > 0.5,
        t["runner"],
        t["steady"],
    ]
    unit = 2 * r + i // 5

    def group(v):
        return np.bincount(unit, v, minlength=2 * len(d))[unit]

    team = np.c_[
        group(t["runner"]),
        group(t["prior_turn"]),
        group(t["seen"]),
        group(t["hit"]),
        group(t["fired"]),
        group(t["blind"]),
        group(t["weapon"]),
        group(u[:, -1]),
        group(rate[:, -1]),
    ]
    totals = np.column_stack(
        [group(v) for v in active.T] + [group(age < 2), group(t["fresh"]), group(bits[:, :4].sum(1))]
    )

    def exposure(q):
        a, b = active[q, :2].T
        return np.c_[
            a,
            b,
            a & b,
            age[q] < 2,
            a & ~b,
            bits[q, :4].sum(1),
            a * t["weapon"],
            a * t["blind"],
            a * t["runner"],
            a * t["seen"],
            a * t["steady"],
            a * t["quiet"],
        ]

    own = exposure(np.arange(len(i)))
    wrong = exposure(alt)
    a, b = active[:, 2:4].T
    lag = np.c_[
        a,
        b,
        a & b,
        bits[:, 8:10].any(1),
        a & ~b,
        bits[:, 8:12].sum(1),
        a * t["weapon"],
        a * t["blind"],
        a * t["runner"],
        a * t["seen"],
        a * t["steady"],
        a * t["quiet"],
    ]
    blocks = dict(state=legacy[:, cols["raw"]], trend=trend, team=team, total=totals, own=own, wrong=wrong, lag=lag)
    offset = 0
    ids = {}
    for key, value in blocks.items():
        ids[key] = np.arange(offset, offset + value.shape[1])
        offset += value.shape[1]

    def use(*keys):
        return np.concatenate([ids[k] for k in ("state", "trend", "team", *keys)])

    forms = dict(
        base=use(),
        solo=use("own"),
        total=use("total"),
        actual=use("total", "own"),
        wrong=use("total", "wrong"),
        lag=use("total", "lag"),
    )
    return np.column_stack(list(blocks.values())), forms, bits, rows, friend


def labels(d, h, t):
    from defuseaudit16 import round_limits

    x, v = future(d, h)
    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    r, i = t["r"], t["i"]
    s = np.searchsorted(pre, r)
    np.testing.assert_array_equal(v, round_limits(d)[pre, None] >= np.array([16, 32, 64]))
    death = targets(t)["death"]
    dead = (death > 0) & (death <= 128)
    after = x[s, :, i]
    live = after[:, :, 4] > 0
    expected = v[s] & ((death[:, None] == 0) | (death[:, None] > np.array([16, 32, 64])))
    assert not (live & ~expected).any()
    skipped = expected & ~live
    print("pose holes", skipped.sum(0), flush=True)
    t.update(complete=~skipped.any(1), survive=live[:, 1])
    old = h[r, -1, i]
    delta = wrap(after[:, :, 3] - old[:, None, 3])
    turn = (np.abs(delta) >= 30) & live
    dist = np.linalg.norm(after[:, :, :2] - old[:, None, :2], axis=2)
    brake = (dist[:, 1] < 30) & live[:, 1] & t["runner"]
    delay = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r, i]
    fire = (delay > 0) & (delay <= 64)
    early = (delay > 0) & (delay <= 32)
    unit = 2 * r + i // 5

    def shared(a):
        both = np.bincount(unit, a, minlength=2 * len(d))[unit] >= 2
        return a & both

    kills = targets(t)["hurt"]
    safe = (~dead) & ~((kills > 0) & (kills <= 128))
    tasks = {
        "turn": turn[:, 1],
        "brake": brake,
        "fire": fire,
        "join": shared(fire),
        "pivot": shared(turn[:, 1]),
        "death": dead,
        "safe": safe,
        "early_fire": early,
        "fast_turn": turn[:, 0],
    }
    return tasks, after


def fit(d, r, x, y, forms):
    """Multi-output version of prismcue16.ridge sharing training statistics."""
    from exactbridge16 import partners

    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_inverse=True, return_index=True)
    blocks = [np.flatnonzero(g == j) for j in range(len(ix))]
    splits = list(partners(d, r[ix], 0, "both", True))
    np.testing.assert_array_equal(sum(te.astype(int) for _, te in splits), np.ones(len(ix)))
    gram = np.stack([x[k].T @ x[k] for k in blocks])
    goal = np.stack([x[k].T @ y[k].astype(float) for k in blocks])
    pred = {key: np.zeros(y.shape) for key in forms}
    for train, test in splits:
        take = np.concatenate([blocks[j] for j in np.flatnonzero(test)])
        stat = gram[train].sum(0)
        cov = goal[train].sum(0)
        for key, c in forms.items():
            shrinkage = np.eye(len(c)) * 20
            shrinkage[0, 0] = 0
            coef = np.linalg.solve(stat[np.ix_(c, c)] + shrinkage, cov[c])
            pred[key][take] = (x[np.ix_(take, c)] @ coef).clip(0, 1)
    return pred


def flank(d, h, t, rows, bits, after):
    """Spectator-only audit. Recover one coarse side for a pulse after labels."""
    r, i = t["r"], t["i"]
    chosen = t["step_now"]
    source = rows[rows[:, 2] < 32]
    k, j, lag = source[:, :3].T.astype(int)
    q = np.full((len(d), 10), -1)
    q[r, i] = np.arange(len(i))
    old = h[k, -2, :, :3]
    end = h[k, -1, :, :3]
    f = lag[:, None, None].astype("f") / 32
    pos = (1 - f) * end + f * old
    delta = source[:, None, 4:] - pos
    nearby = np.linalg.norm(delta, axis=2) <= source[:, None, 3]
    u, a = np.where(nearby & (q[k] >= 0) & (np.arange(10) != j[:, None]))
    n = q[k[u], a]
    match = (lag[u] // 8 == t["age"][n]) & chosen[n]
    u, n, a = u[match], n[match], a[match]
    assert (bits[n, lag[u] // 8]).all()
    cnt = np.bincount(n, minlength=len(i))
    np.testing.assert_array_equal(cnt > 0, chosen)
    # Exactly one local sound in the newest unmatched bin. No source
    # identity, range or bearing is used in any prediction.
    ok = cnt[n] == 1
    u, n, a = u[ok], n[ok], a[ok]
    yaw0 = h[r[n], -2, a, 3]
    vec = delta[u, a, :2]
    deg = wrap(np.rad2deg(np.arctan2(vec[:, 1], vec[:, 0])) - yaw0)
    flank = (abs(deg) >= 45) & (abs(deg) <= 135)
    sign = np.sign(deg)
    late = h[r[n], -1, a, 3]
    ago = h[r[n], -3, a, 3]
    # Rotation by at least 20 degrees to source side or mirrored side.
    early = after[n, 0, 3]
    later = after[n, 1, 3]
    end = after[n, 2, 3]
    q0 = t["quiet"][n]
    fresh = t["fresh"][n]
    current = t["weapon"][n] & ~t["blind"][n]
    start_speed = np.linalg.norm(h[r[n], -2, a, :2] - h[r[n], -3, a, :2], axis=1)
    pretrend = abs(wrap(yaw0 - ago)) <= 10
    still = abs(wrap(late - yaw0)) <= 10
    checks = dict(
        all=flank,
        quiet=flank & q0,
        fresh=flank & q0 & fresh,
        steady=flank & q0 & fresh & pretrend & current,
        fixed=flank & q0 & fresh & pretrend & current & still,
        still=flank & q0 & fresh & current & still & (start_speed < 25),
        earliest=flank & q0 & fresh & (lag[u] >= 16),
        latest=flank & q0 & fresh & (lag[u] < 16),
        clean=flank & q0 & fresh & current & t["survive"][n] & ~t["hit"][n],
        left=flank & q0 & fresh & (deg > 0),
        right=flank & q0 & fresh & (deg < 0),
    )
    turns = dict(
        prior=wrap(yaw0 - ago),
        during=wrap(late - yaw0),
        next16=wrap(early - late) * (after[n, 0, 4] > 0),
        next32=wrap(later - late) * (after[n, 1, 4] > 0),
        later32=wrap(end - later) * (after[n, 2, 4] > 0),
    )
    result = []
    for label, m in checks.items():
        if m.sum() < 40:
            continue
        compare = bootstrap(d, r[n[m]])
        for key, angle in turns.items():
            if label not in ("all", "quiet", "fresh", "steady", "earliest", "latest") and key != "next32":
                continue
            z = (angle * sign)[m]
            positive = (z >= 20) & (z <= 150)
            negative = (z <= -20) & (z >= -150)
            result.append(
                dict(
                    score="spectator",
                    scope=label,
                    task=key,
                    n=m.sum(),
                    events=positive.sum(),
                    opposite=negative.sum(),
                    rate=positive.mean(),
                    other=negative.mean(),
                    **compare(positive.astype(float) - negative),
                )
            )
    return result


def contrasts(d, t, tasks, estimates):
    r, i = t["r"], t["i"]
    group = 2 * r + i // 5
    size = 2 * len(d)
    q = t["quiet"]
    current = t["step_now"]
    cohorts = dict(
        quiet=q,
        steady=q & t["steady"] & t["weapon"] & ~t["blind"],
        fresh=q & ~t["step_past"],
        cue=q & t["anonymous"],
        ready=q & t["weapon"] & ~t["blind"],
        clean=q & t["weapon"] & ~t["blind"] & t["steady"] & ~t["own_steps"],
    )
    rows = []
    for j, (task, target) in enumerate(tasks.items()):
        if task not in ("turn", "brake", "fire", "join", "pivot", "death"):
            continue
        for label, cohort in cohorts.items():
            if label not in ("quiet", "steady", "cue", "clean") and task not in ("turn", "fire"):
                continue
            if task == "brake":
                cohort = cohort & t["runner"]
            x = cohort & current
            y = cohort & ~current
            na = np.bincount(group[x], minlength=size)
            nb = np.bincount(group[y], minlength=size)
            use = np.flatnonzero((na > 0) & (nb > 0))
            if len(use) < 40:
                continue

            def means(z, x=x, y=y, use=use, na=na, nb=nb):
                return (
                    np.bincount(group[x], z[x], minlength=size)[use] / na[use],
                    np.bincount(group[y], z[y], minlength=size)[use] / nb[use],
                )

            a, b = means(target)
            compare = bootstrap(d, use // 2)
            rows.append(
                dict(
                    score="paired", scope=label, task=task, n=len(use), rate=a.mean(), other=b.mean(), **compare(a - b)
                )
            )
            for key in ("total", "actual"):
                u, v = means(estimates[key][:, j])
                rows.append(
                    dict(
                        score="residual",
                        scope=label,
                        task=task,
                        model=key,
                        n=len(use),
                        rate=(a - b).mean(),
                        estimate=(u - v).mean(),
                        **compare((a - b) - (u - v)),
                    )
                )
    return rows


def comparable(d, h, t, bits, after):
    """Spectator sensitivity using silent opponents matched within demo."""
    from scipy.spatial import cKDTree

    r, i = t["r"], t["i"]
    # Restrict both populations before the response. A quiet receiver,
    # fresh line of possible audio, and nearby lateral opponent.
    ids = np.flatnonzero(t["quiet"] & ~bits[:, 4:].any(1) & t["weapon"] & ~t["blind"])
    r, i = r[ids], i[ids]
    q = np.arange(len(r))
    slots = (1 - i // 5)[:, None] * 5 + np.arange(5)
    now = h[r, -1, i]
    prev = h[r, -2, i]
    earlier = h[r, -3, i]
    source = h[r[:, None], -1, slots]
    distance = np.linalg.norm(source[:, :, :3] - now[:, None, :3], axis=2)
    delta = source[:, :, :2] - now[:, None, :2]
    angle = wrap(np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - now[:, None, 3])
    flank = (abs(angle) >= 45) & (abs(angle) <= 135) & (distance <= 1100) & (source[:, :, 5] > 0)
    j = np.where(flank, distance, np.inf).argmin(1)
    a = slots[q, j]
    # Latest emission position and radius, at the same interpolated receiver.
    sound = np.load(OUT / "demosound-local.npz")["events"][r, -1, a, 1]
    f = sound[:, 1, None] / 32
    inside = np.linalg.norm(now[:, :3] * (1 - f) + prev[:, :3] * f - sound[:, 3:6], axis=1) <= sound[:, 2]
    active = (sound[:, 0] > 0) & inside & t["step_now"][ids]
    silent = (sound[:, 0] == 0) & ~t["step_now"][ids]
    use = flank.any(1)
    gun = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any((1, 2))[r]
    ally_sight = np.load(OUT / "pastview-local.npz")["possible"][r, -3:]
    team = i[:, None] // 5 == np.arange(10) // 5
    team_seen = (ally_sight & team[:, None, :, None] & ~team[:, None, None, :]).any((1, 2, 3))
    fixed = (abs(wrap(now[:, 3] - prev[:, 3])) <= 10) & (abs(wrap(prev[:, 3] - earlier[:, 3])) <= 10)
    # Align candidates without using future turns. Same demo, side
    # and flank sign. Closest one-to-one pairs within those strata.
    deg = angle[q, j]
    toward = np.sign(deg)
    old = wrap(prev[:, 3] - earlier[:, 3])
    before = wrap(now[:, 3] - prev[:, 3])
    direction = np.deg2rad(now[:, 3])
    speed = np.linalg.norm(now[:, :2] - prev[:, :2], axis=1)
    their_speed = np.linalg.norm(h[r, -1, a, :2] - h[r, -2, a, :2], axis=1)
    match = np.c_[
        distance[q, j] / 200,
        deg / 30,
        speed / 50,
        old / 45,
        before / 45,
        now[:, :3] / [900, 900, 200],
        np.cos(direction),
        np.sin(direction),
        d.seconds.to_numpy()[r] / 60,
    ]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r] * 4 + 2 * (i // 5) + (deg > 0)
    post = after[ids]
    angle_next = wrap(post[:, 1, 3] - now[:, 3]) * (post[:, 1, 4] > 0)
    rows = []
    for label, mask in dict(
        all=use,
        stable=use & fixed,
        clean=use & fixed & ~gun & ~team_seen,
        pace=use,
        still=use & fixed & (speed < 25),
        trimmed=use & fixed,
        trim_clean=use & fixed & ~gun & ~team_seen,
    ).items():
        metric = np.c_[match, their_speed / 30] if label == "pace" else match
        pairs = []
        for g in np.unique(group[mask & active]):
            aa = np.flatnonzero(mask & active & (group == g))
            bb = np.flatnonzero(mask & silent & (group == g))
            if not len(bb):
                continue
            if label in ("trimmed", "trim_clean"):
                from scipy.spatial.distance import cdist

                ok = (abs(speed[aa, None] - speed[bb]) <= 25) & (abs(their_speed[aa, None] - their_speed[bb]) <= 10)
                ok &= (abs(deg[aa, None] - deg[bb]) <= 30) & (abs(distance[q, j][aa, None] - distance[q, j][bb]) <= 250)
                cost = np.where(ok, cdist(metric[aa], metric[bb]), np.inf)
                have = ok.any(1)
                aa = aa[have]
                dist = cost[have].min(1)
                which = cost[have].argmin(1)
            else:
                dist, which = cKDTree(metric[bb]).query(metric[aa])
            order = np.argsort(dist, kind="stable")
            winner = order[np.unique(which[order], return_index=True)[1]]
            pairs.extend(zip(aa[winner], bb[which[winner]], strict=True))
        if len(pairs) < 40:
            continue
        left, right = np.array(pairs).T
        interval = bootstrap(d, r[left])
        for key, value in dict(
            prior=old,
            during=before,
            next32=angle_next,
            range=distance[q, j],
            observer_speed=speed,
            opponent_speed=their_speed,
        ).items():
            if key in ("prior", "during", "next32"):
                effect = np.where((abs(value) >= 20) & (abs(value) <= 150), np.sign(value) * toward, 0.0)
            else:
                effect = value
            rows.append(
                dict(
                    score="spectator_matched",
                    scope=label,
                    task=key,
                    n=len(left),
                    rate=effect[left].mean(),
                    other=effect[right].mean(),
                    **interval(effect[left] - effect[right]),
                )
            )
    return rows


def evaluate(d, t, tasks, estimates):
    r, i = t["r"], t["i"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    q = t["quiet"]
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    fresh = t["fresh"]
    result = []
    tests = [
        ("solo", "base"),
        ("total", "base"),
        ("actual", "solo"),
        ("actual", "total"),
        ("actual", "wrong"),
        ("actual", "lag"),
    ]
    for j, (task, value) in enumerate(tasks.items()):
        eligible = t["runner"] if task == "brake" else r >= 0
        ix = order[(eligible & q)[order]]
        first = ix[np.unique(seq[ix], return_index=True)[1]]
        scopes = dict(
            all=eligible,
            quiet=q,
            first=np.isin(np.arange(len(r)), first),
            cue=q & t["step_now"],
            none=q & ~t["step_now"],
            fresh=q & fresh,
            clear=q & t["steady"] & t["weapon"] & ~t["blind"],
            peer=q & t["other"],
        )
        for label, mask in scopes.items():
            keep = mask & eligible
            if keep.sum() < 50:
                continue
            interval = bootstrap(d, r[keep])
            y = value[keep]
            for model, ref in tests:
                if label not in ("all", "quiet", "first") and not (model == "actual" and ref == "total"):
                    continue
                if label == "first" and task not in ("fire", "turn", "brake", "join", "death"):
                    continue
                p = estimates[model][keep, j]
                p0 = estimates[ref][keep, j]
                loss = (p - y) ** 2
                base = (p0 - y) ** 2
                result.append(
                    dict(
                        score="brier",
                        scope=label,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(y),
                        events=y.sum(),
                        rate=y.mean(),
                        estimate=p.mean(),
                        base=base.mean(),
                        brier=loss.mean(),
                        **interval(base - loss),
                    )
                )
    return result


def main():
    d, h = development()[:2]
    t, old, forms, _ = covariates(d, h)
    x, design, bits, rows, friend = matrix(d, h, t, old, forms)
    del old, friend
    tasks, after = labels(d, h, t)
    assert t["complete"].all()
    fitted = fit(d, t["r"], x, np.column_stack(list(tasks.values())), design)
    runner = t["runner"]
    braking = fit(d, t["r"][runner], x[runner], tasks["brake"][runner, None], design)
    for key in fitted:
        fitted[key][runner, list(tasks).index("brake")] = braking[key][:, 0]
        fitted[key][~runner, list(tasks).index("brake")] = 0
    report = evaluate(d, t, tasks, fitted)
    report.extend(contrasts(d, t, tasks, fitted))
    report.extend(flank(d, h, t, rows, bits, after))
    report.extend(comparable(d, h, t, bits, after))
    np.savez_compressed(
        OUT / "bayview-local.npz",
        r=t["r"],
        i=t["i"],
        quiet=t["quiet"],
        fresh=t["fresh"],
        now=t["step_now"],
        past=t["step_past"],
        labels=np.array(list(tasks)),
        actual=fitted["actual"],
        total=fitted["total"],
        **tasks,
    )
    pd.DataFrame(report).to_csv(OUT / "bayview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()

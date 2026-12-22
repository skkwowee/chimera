"""Diopside. Which outside shooters convert a shot into damage?

On each Augite helper impact, score each outside actor through the
earliest of the first trio death inclusive, original kill +128 ticks,
round end or +16 ticks. K was the original killer. H is K's teammate
landing a nonlethal firearm hit on R. K, H and R are all alive and are
excluded as shooters. This is spectator replay on development only.

Prior uses Aegirine's gun and hit heads with Augite's recipient model.
Keep the same gun and recipient probabilities across comparisons.
Fit Burst only on outside actors with a later firearm report in the
broad development training sample. Estimate same-tick damage on the
first discharge, a second discharge after a miss, then any later
damage given this retry. A gun report itself gives no target. A hit
means opposing firearm damage and the assigned name is its first
recipient, sharing same-tick ties. Paths score four mutually exclusive
outcomes given firing. First-hit, late-hit, miss-retry with no damage,
or no further discharge after a miss. Integrate over forecast initial
discharge delay (1..4, 5..8, 9..16 ticks), never actual held delay.
For a scheduled cutoff before 16 ticks, linearly discount retry exposure
for two to six ticks remaining beyond each bin center.

Use Augite's most aligned opponent from -1 headings and standing rays.
Obtain a pose five or more ticks back from the last known Refuge
anchor. Fall back to the -17 pose when needed. Compare the latest
stride to the previous one and project relative movement along the
fixed aim ray to estimated burst timing, using prior shot gaps.
Equipment, stance and flash reports use a Refuge sample no later
than impact. Movement, visibility and trigger stability are estimates
only. A teammate's movement, gunfire or hearing is not inferred.

Tuned adds training-only trio intercept corrections to each stage at
observed delays using in-sample predictions, prior precision six.
Track uses Augite's projected geometry. Direct shares Burst features
but fits damage given firing outright. Base drops added movement and
cadence blocks. No_stride and No_reports refit without each block.
Early shifts gun history back 16 ticks, Borrow cycles it across living
same-side outsiders where possible, Reverse and Stale alter the latest
stride. Shuffle reverses delay weights and Constant uses training rates.
These controls change the damage stage only. Positive loss differences
favor Burst. Intervals resample series 10,000 times with forecasts fixed.
Strict excludes teams, event and map. Teams allows map. Maps excludes
map alone. First uses the earliest eligible trio per round. Alarms take
the first crossing per round with the highest pair probability, counting
tied hits as correct. Lead is median seconds on hits. Selected examples.
"""

import numpy as np
import pandas as pd
from augitecue16 import (
    OUT,
    assemble,
    choice,
    clocks,
    data,
    expit,
    first,
    history,
    inventory,
    learn,
    logistic,
    observations,
    pool,
    position,
    slot,
    summarize,
    transform,
    window,
)


def sources(d, e, z, o):
    r, t, h, p, x, sev = pool(d, e)
    k, _, _, _, _, _, _ = history(e, r, t, h, p, x, sev)
    n = len(r)
    indices = np.r_[np.arange(n), z["index"]]
    r, t, h, p, x, sev = (a[indices] for a in (r, t, h, p, x, sev))
    k = np.r_[k, z["k"]]
    duration = np.minimum(16, np.r_[np.full(n, 16), z["deadline"]])
    i, u = window(e, r, t, duration)
    _, tick, src, dst, g, b, amount = u.T
    dt = tick - t[i]
    dead = (b == 1) & ((dst == k[i]) | (dst == h[i]) | (dst == p[i]))
    stop = np.full(len(r), 999)
    np.minimum.at(stop, i[dead], dt[dead])
    gun = (src >= 0) & (b == 2) & (g == 1) & (dt <= stop[i])
    base = np.full((len(t), 10), 999)
    np.minimum.at(base, (i[gun], src[gun]), dt[gun])
    again = gun & (dt > base[i, src])
    follow = np.full((len(t), 10), 999)
    np.minimum.at(follow, (i[again], src[again]), dt[again])
    a, actor = o["row"], o["actor"]
    np.testing.assert_array_equal(base[a, actor], o["y"][:, 0])
    shot, wound = o["y"][:, :2].T
    repeat = follow[a, actor]
    assert not ((wound < 999) & (wound != shot) & (wound < repeat)).any()
    labels = np.c_[
        shot <= 16, (wound == shot) & (shot <= 16), (wound != shot) & (repeat <= 16), (wound <= 16) & (wound != shot)
    ]
    for group in (a < n, a >= n):
        print(
            "opportunities shot/first/retry/convert",
            group.sum(),
            labels[group].sum(0),
            [labels[group & (shot >= l) & (shot <= u)].sum(0).tolist() for l, u in ((1, 4), (5, 8), (9, 16))],
            flush=True,
        )
    return r, t, h, k, p, x, sev, labels


def intermediate(r, t, x):
    # Join the most recent preplant injury anchor already observed.
    # No use of a pose if its anchor or the pose is after the reading.
    with np.load(OUT / "refugegrid-local.npz") as b:
        tick = b["tick"]
        source = b["r"] * 10**7 + tick
        ref = r * 10**7 + t
        i = np.searchsorted(source, ref, side="right") - 1
        elapsed = ref - source[i]
        off = b["off"]
        ok = (i >= 0) & (elapsed >= 0) & (elapsed <= 320)
        assert np.all(b["r"][i[ok]] == r[ok])
        sample = b["x"]

        def lookup(age):
            j = np.searchsorted(off, elapsed - age, side="right") - 1
            lag = elapsed - off[j]
            valid = ok & (j >= 0) & (lag <= age + 10)
            assert (lag[valid] >= age).all()
            got = np.zeros((len(t), 10, sample.shape[3]), "f")
            got[valid] = sample[i[valid], j[valid]]
            return got, lag, valid

        cur, lag, known = lookup(0)
        mid, dt, valid = lookup(5)
    weight = np.where(valid, dt - 1, 16)
    middle = np.where(valid[:, None, None], mid[:, :, :5], x[:, 1, :, :5])
    assert (weight > 0).all()
    return cur, known, middle, weight


def sequence(e, r, t, a, actor, shift):
    # Up to 64 ticks of unique shot and damage reports.
    i, u = window(e, r, t - 64 - shift, 64)
    _, tick, src, dst, g, b, amount = u.T
    age = t[i] - tick - shift
    shot = (src >= 0) & (b == 2) & (g == 1)
    hit = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (b == 0) & (g == 1) & (amount > 0)
    burst = np.zeros((len(t), 10, 64), bool)
    burst[i[shot], src[shot], age[shot]] = True
    seen = burst[a, actor]
    burst[i[hit], src[hit], age[hit]] = False
    miss = burst[a, actor]
    elapsed = np.where(seen, np.arange(64), 999)
    last, prior, older = np.sort(elapsed, axis=1)[:, :3].T
    gap = prior - last
    active = last <= 8
    chain = active & (gap <= 9)
    regular = chain & (older - prior <= 9)
    beats = np.where(chain, gap, 6).clip(3, 10)
    due = np.where(active, beats - last, 6).clip(1, 10)

    def count(v, n):
        return v[:, :n].sum(1)

    return dict(
        last=last,
        due=due,
        active=active,
        chain=chain,
        features=np.c_[
            np.exp(-last / 8),
            active,
            last <= 2,
            chain,
            regular,
            chain & (gap < 6),
            active & (due <= 2),
            np.exp(-due / 4),
            count(seen, 16),
            count(seen, 32),
            count(seen, 64),
            count(miss, 16),
            count(miss, 32),
            count(seen, 32) == count(miss, 32),
        ],
    )


def build(d, z, e, o, w):
    r, t, h, k, p, x, sev, labels = sources(d, e, z, o)
    a, actor = o["row"], o["actor"]
    present, valid, mid, interval = intermediate(r, t, x)
    xyz, forward = position(x, 0)
    earlier, before = position(x, 1)
    halfway, previous = position(mid[:, None], 0)
    inc = (xyz - halfway) / interval[:, None, None]
    velocity = (xyz - earlier) / 16
    stale = (halfway - earlier) / (16 - interval).clip(1)[:, None, None]
    stale = np.where((interval <= 12)[:, None, None], stale, velocity)
    viewer = forward[a, actor]
    now = xyz[a, actor]
    x0 = present[a, actor]
    b = w["bank"]
    lane = w["sightline"]
    front = (lane[:, :, 0] + lane[:, :, 2] + b[:, :, 13] * w["enemy"]).argmax(1)
    ix = np.arange(len(a)), front
    to = xyz[a, front] - now
    size = np.linalg.norm(to, axis=1).clip(1)
    rival = present[a, front]
    duck = np.where(valid[a], (x0[:, 11] - rival[:, 11]).clip(-1, 1), 0.0)
    to[:, 2] += 18 * duck

    def length(vec):
        return np.linalg.norm(vec, axis=1)

    def cone(vec, ray):
        displacement = vec - (vec * ray).sum(1).clip(min=0)[:, None] * ray
        displacement[:, 2] -= displacement[:, 2].clip(0, 28)
        return np.exp(-length(displacement) / 18)

    focus = cone(to, viewer)
    center = np.exp(-w["aim"][ix] / 4)
    nearby = np.exp(-size / 850)
    aim_before = cone(halfway[a, front] - halfway[a, actor], previous[a, actor])
    own = sequence(e, r, t, a, actor, 0)
    old = sequence(e, r, t, a, actor, 16)
    np.testing.assert_array_equal(own["last"].clip(0, 64), o["own"].clip(0, 64))
    # Approximate pressure on the trio can truncate the outside sequence.
    ready = valid[a]
    state = np.c_[
        ready,
        ready & (x0[:, 8] <= 2),
        x0[:, 9],
        x0[:, 10],
        x0[:, 11],
        x0[:, 14] > 0,
        rival[:, 11],
        rival[:, 14] > 0,
        x0[:, 7] / 5000,
    ]
    base = np.c_[
        o["friendly"],
        o["bank"][:, 1],
        b[ix][:, [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 17, 18]],
        lane[ix][:, [0, 1, 4, 5]],
        focus,
        focus**2,
        center * nearby,
        state,
        sev[a, 0] / 100,
        sev[a, 1] / 100,
    ]

    def context(v, prev, seq):
        active = seq["active"]
        due = seq["due"]
        high = seq["chain"]
        speed = length(v[a, actor])
        pace = length(v[a, front])
        last = length(prev[a, actor])
        target = length(prev[a, front])
        stop = (speed < 1.0) & (last >= 1.0)
        still = np.exp(-speed)
        travel = v[a, front] - v[a, actor]
        drift = length(np.cross(travel, viewer))
        arrive = cone(to + travel * due[:, None], viewer)
        later = cone(to + travel * (due + 6)[:, None], viewer)
        lock = length(viewer - previous[a, actor])
        stable = np.exp(-lock * 12)
        fixed = np.c_[
            speed,
            still,
            (speed > 1),
            pace,
            last,
            target,
            stop,
            (pace < 1.0) & (target >= 1.0),
            drift,
            aim_before,
            aim_before * focus,
            stable,
            stable * focus,
            cone(to + travel * 5, viewer),
            cone(to - travel * 5, viewer),
            focus * still,
        ]
        rhythm = np.c_[seq["features"], active * focus, high * focus, active * center, high * nearby]
        pair = np.c_[arrive, arrive * focus, later, high * arrive, active * still, active * stop, high * stable]
        return fixed, rhythm, pair

    fixed, rhythm, pair = context(inc, stale, own)
    assert np.isfinite(np.c_[base, fixed, rhythm, pair]).all()
    rival = o["rival"]
    alt = {key: val[rival] for key, val in own.items()}

    def extra(v, prev, seq):
        return np.c_[base, *context(v, prev, seq)]

    controls = dict(
        early=extra(inc, stale, old),
        borrow=extra(inc, stale, alt),
        reverse=extra(-inc, stale, own),
        stale=extra(stale, stale, own),
    )
    print(
        "pose",
        np.mean(ready),
        "held",
        ready[a >= o["n"]].mean(),
        "duration",
        np.quantile(interval[a], [0, 0.25, 0.5, 0.75, 1]),
        "features",
        base.shape,
        fixed.shape,
        rhythm.shape,
        pair.shape,
        flush=True,
    )
    return dict(
        base=base,
        steady=np.c_[base, rhythm],
        mute=np.c_[base, fixed],
        full=np.c_[base, fixed, rhythm, pair],
        controls=controls,
        labels=labels,
        speed=length(inc[a, actor]),
        active=own["active"],
        due=own["due"],
        front=front,
    )


def setup():
    d, e, z, r, y, b = assemble()
    v = observations(d, e, z, b)
    o = data(d, e, z, b, v)
    w = inventory(d, e, z, o)
    pack = build(d, z, e, o, w)
    return d, z, r, o, w, pack


def stage(x, y, s, tests, route, duration, local):
    # Three bin design. Fit only at the actual first-shot bin in training.
    basis = np.eye(3) * 2.0
    features = np.c_[x, basis[s]]
    hit = y[:, 1]
    miss = ~hit
    again = y[:, 2]
    mat = np.column_stack(
        [
            logistic(features, hit, penalty=120),
            logistic(features[miss], again[miss], penalty=120),
            logistic(features[again], y[again, 3], penalty=120),
        ]
    )

    def forecast(a, mix, offset=0.0):
        z = a @ mat[:-3]
        probs = expit(z[:, None, :] + (basis @ mat[-3:])[None, :, :] + offset)
        one, second, follow = probs.transpose(2, 0, 1)
        room = np.minimum(duration, 16)[:, None] - np.array([2.5, 6.5, 12.5])
        # A shorter known observation budget can censor a retry.
        avail = np.clip((room - 2) / 4, 0, 1) / np.clip((16 - np.array([2.5, 6.5, 12.5]) - 2) / 4, 0.1, 1)
        repeat = (1 - one) * second * avail
        return np.column_stack([(v * mix).sum(1) for v in (one, repeat, repeat * follow, one + repeat * follow)])

    result = {name: forecast(test, route) for name, test in tests.items()}
    if "burst" in tests:
        tune, state, lag = local
        logits = np.c_[tune, basis[lag]] @ mat
        active = np.c_[np.ones(len(state), bool), ~state[:, 1], state[:, 2]]
        offset = np.zeros(3)
        for _ in range(7):
            p = expit(logits + offset)
            offset += (((state[:, 1:] - p) * active).sum(0) - 6 * offset) / ((p * (1 - p) * active).sum(0) + 6)
        result["tuned"] = forecast(tests["burst"], route, offset)
        result["shuffle"] = forecast(tests["burst"], route[:, ::-1])
        # No delay prediction. Use training prevalence among shots.
        count = np.bincount(s, minlength=3)
        result["constant"] = forecast(tests["burst"], count / count.sum())
    return result


def fit(z, o, w, b, cv, wide):
    n = o["n"]
    a = o["row"]
    q = np.flatnonzero(a >= n)
    labels = b["labels"]
    firing = labels[:, 0]
    y = w["y"]
    enemy = w["enemy"]
    gun = np.full(len(q), np.nan)
    choice_probs = np.full((len(q), 10), np.nan)
    paths = {}
    results = {}
    lane = w["sightline"]
    pos = np.arange(len(a)), b["front"]
    barrel = np.c_[o["bank"][:, :12], o["bank"][:, 23:28], w["bank"][pos], lane[pos], lane.max(1)]
    for train, test in zip(*cv, strict=True):
        tr = train[a] & (a < n)
        te = test[a] & (a >= n)
        if not te.any():
            continue
        j = te[q]
        g = learn(o["bank"], o["y"], tr, te, o["limit"])[0]
        gun[j] = g[:, 2]
        route = np.diff(g[:, :3], axis=1, prepend=0.0) / g[:, 2, None]
        assert np.allclose(route.sum(1), 1)
        use = tr & (o["y"][:, 1] <= 16)
        allocate = choice(w["bank"][use], y[use], enemy[use], 18.0)
        choice_probs[j] = allocate(w["bank"][te], enemy[te])
        use = tr & firing
        truth = labels[use]
        hit = truth[:, 1] | truth[:, 3]
        s = np.searchsorted([4, 8, 16], o["y"][use, 0])

        def keep(bank, key, u, j=j):
            bank.setdefault(key, np.full((len(q), *u.shape[1:]), np.nan))[j] = u

        keep(results, "prior", g[:, 3] / g[:, 2])
        x, standard = transform(barrel, use)
        keep(results, "track", expit(standard(barrel[te]) @ logistic(x, hit, penalty=64)))
        for key, tag in (("full", "burst"), ("base", "base"), ("steady", "no_stride"), ("mute", "no_reports")):
            if key not in ("full", "base") and not wide:
                continue
            x, standard = transform(b[key], use)
            tests = {tag: standard(b[key][te])}
            local = None
            if key == "full":
                narrow = train[a] & (a >= n) & firing
                local = standard(b[key][narrow]), labels[narrow], np.searchsorted([4, 8, 16], o["y"][narrow, 0])
                keep(results, "direct", expit(tests[tag] @ logistic(x, hit, penalty=120)))
                if wide:
                    tests.update({name: standard(raw[te]) for name, raw in b["controls"].items()})
            for name, t in stage(x, truth, s, tests, route, o["limit"][te], local).items():
                keep(paths, name, t)
                keep(results, name, t[:, 3])
    for val in [*paths.values(), *results.values(), gun, choice_probs]:
        assert np.isfinite(val).all() and val.min() >= 0 and val.max() <= 1
    assert np.allclose(choice_probs.sum(1), 1)
    return q, gun, choice_probs, results, paths


def alarms(rows, z, o, w, b, q, g, cp, results):
    idx = o["row"][q] - o["n"]
    who = cp.argmax(1)
    y = w["y"][q]
    hit = y.sum(1) > 0
    shot = b["labels"][q, 0]
    total = len(first(z, np.unique(idx)))
    for key in ("prior", "track", "direct", "tuned", "burst"):
        prob = results[key]
        score = prob * g * cp.max(1)
        best = np.full(len(z["r"]), -1.0)
        np.maximum.at(best, idx, score)
        ties = np.flatnonzero(best[idx] == score)
        win = np.full(len(best), len(idx))
        np.minimum.at(win, idx[ties], ties)
        for threshold in (0.25, 0.5):
            x = first(z, np.flatnonzero(best >= threshold), best)
            if not len(x):
                continue
            j = win[x]
            ok = y[j, who[j]] > 0
            errors = ~ok
            silent = ~shot[j]
            miss = shot[j] & ~hit[j]
            wrong = hit[j] & errors
            assert ok.sum() + silent.sum() + miss.sum() + wrong.sum() == len(j)
            rows.append(
                dict(
                    panel="alarm",
                    scope="round",
                    split="strict",
                    design=key,
                    endpoint="pair",
                    n=len(j),
                    one=score[j].mean(),
                    two=ok.mean(),
                    threshold=threshold,
                    hits=ok.sum(),
                    rounds=total,
                    median_s=np.median(o["y"][q[j[ok]], 1]) / 64 if ok.any() else np.nan,
                    no_shot=silent.sum(),
                    no_damage=miss.sum(),
                    other=wrong.sum(),
                    report_p=g[j].mean(),
                    damage_if_shot=prob[j][shot[j]].mean(),
                )
            )
            if key != "burst" or threshold > 0.25:
                continue
            for sel in (ok & b["labels"][q[j], 3], ok & ~b["labels"][q[j], 3], miss, silent, wrong):
                if sel.any():
                    pick = j[np.argmax(sel * score[j])]
                    i = idx[pick]
                    f = z["frame"].iloc[i]
                    u = q[pick]
                    print(
                        "example",
                        f.series,
                        f.demo,
                        f["round"],
                        z["t"][i],
                        "K H R",
                        *(slot(z[k][i]) for k in ("k", "h", "target")),
                        "from",
                        slot(o["actor"][u]),
                        "to",
                        slot(who[pick]),
                        "score p_shot p_damage",
                        np.round([score[pick], g[pick], prob[pick]], 4),
                        "last speed",
                        o["own"][u],
                        round(b["speed"][u] * 64, 2),
                        "lag",
                        o["y"][u, :2],
                        "win",
                        z["win"][i],
                        flush=True,
                    )


def report(rows, z, o, w, b, split, q, g, cp, results, paths):
    ix = o["row"][q] - o["n"]
    table = z["frame"].iloc[ix]
    actor = b["labels"][q]
    fired = actor[:, 0]
    y = w["y"][q]
    hit = y.sum(1)
    assert np.array_equal(hit > 0, actor[:, 1] | actor[:, 3])
    chosen = first(z, np.unique(ix))
    core = np.isin(ix, chosen)
    all0 = np.ones(len(q), bool)
    both = paths["burst"]

    def damage(p):
        err = p - hit
        names = p[:, None] * cp - y
        log = -hit * np.log(p.clip(1e-9)) - (1 - hit) * np.log((1 - p).clip(1e-9))
        return np.c_[err**2, log, err**2 + (names**2).sum(1)]

    def cost(p):
        def states(x):
            return np.c_[x[:, 0], x[:, 2], x[:, 1] - x[:, 2], 1 - x[:, 0] - x[:, 1]]

        truth = np.c_[actor[:, 1:4], hit]
        return np.c_[((states(p) - states(truth)) ** 2).sum(1), (p[:, :3] - truth[:, :3]) ** 2]

    def compare(panel, labels, bank, subset):
        for scope, sel in subset.items():
            for key, v in bank.items():
                if key == "burst" or (scope != "all" and key not in ("prior", "track", "direct", "tuned", "base")):
                    continue
                summarize(
                    rows,
                    table.iloc[np.where(sel)[0]],
                    panel,
                    split,
                    scope,
                    key + "_vs_burst",
                    labels,
                    v[sel],
                    bank["burst"][sel],
                )

    keys = ["damage", "log", "named"]
    compare("given_shot", keys, {k: damage(p) for k, p in results.items()}, dict(all=fired, first=fired & core))
    compare("forecast", keys, {k: damage(g * p) for k, p in results.items()}, dict(all=all0, first=core))
    compare(
        "paths", ["sum", "first_hit", "miss_retry", "late_hit"], {k: cost(p) for k, p in paths.items()}, dict(all=fired)
    )
    if split != "strict":
        return
    active = b["active"][q]
    moving = b["speed"][q] >= 1
    second = np.partition(np.where(w["enemy"][q], w["aim"][q], 999), 1, axis=1)[:, 1]
    expected = np.c_[both, results["prior"], results["track"], results["direct"]]
    goal = np.c_[actor[:, 1:4], hit, hit, hit, hit]
    for scope, sel in dict(
        all=all0, active=active, other=~active, moving=moving, settled=~moving, crowded=second <= 15
    ).items():
        idx = sel & fired
        summarize(
            rows,
            table.iloc[np.where(idx)[0]],
            "cal_shot",
            split,
            scope,
            "burst",
            ["first_hit", "miss_retry", "late_hit", "damage", "prior", "track", "direct"],
            expected[idx],
            goal[idx],
        )
    bins = np.searchsorted([4, 8, 16], o["y"][q, 0])
    for j in range(3):
        idx = bins == j
        print("reported", j, idx.sum(), goal[idx, :4].sum(0), np.round(both[idx].sum(0), 2), flush=True)
    alarms(rows, z, o, w, b, q, g, cp, results)


def main():
    d, z, r, o, w, b = setup()
    rows = []
    for split, cv in clocks(d, z, r):
        fitted = fit(z, o, w, b, cv, split == "strict")
        report(rows, z, o, w, b, split, *fitted)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diopsidecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

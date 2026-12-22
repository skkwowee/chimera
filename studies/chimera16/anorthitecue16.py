"""Anorthite. Does silence from other available listeners narrow the source?

Use Axinite's 26,280 quiet helper opportunities at fresh preplant
wounds in development. Forecast at impact. The fixed primary is strict
Brier of profile vs activity for a gun hit on the shooter through +128
ticks or earlier round end. Strict excludes teams, event and map in
training. Maps and teams are overlapping refits. Resample whole series
with fits fixed. Each helper counts once per wound, regardless of later
action or survival. Other targets and mechanism checks are exploratory.

Buffer is Zirconolite's 250ms delayed memory for peers' gun reports.
Current helper information, including their own earlier simulated step
reports, friendly state and current estimated screens remain available.
Share delayed anonymized step bearings from all living non-victim allies
including self (-63..-16, 30 degree bins relative to sender's yaw at
dispatch). Discard any 8 tick bin containing another friendly's steps
inside 1,100 units. Keep the availability mask. Only use step reports
inside 600 units. These are synthetic signals using replay positions.
No claims of audibility, actual communications, intent or causal effect.

Activity controls for friendly masking, who reported, count, pulse
timing, concurrent presence, personal movement, access and proximity.
Profile adds the compatibility of 160 possible gun locations
with each step pulse. Estimate bearings from dispatch yaw and listener
location at the pulse. Treat silent, unmasked listeners as weak evidence
against nearby origins. Allow greater movement uncertainty for older
pulses, and unrelated steps. This requires optimistic knowledge of
which listeners could have reported and precise timestamp alignment.
Do not condition on step producer identities or their actual future.
Positive drops the silence term. Range only uses availability and
report geometry without bearings. Wrong cycles the entire reporting
pose within wound, rotate turns bearings 90 degrees, reverse reflects
time within the window for the geometry only. All keep activity fixed.

Mask uses only the availability of listeners. Team pools step counts.
Shuffle gives the per-listener activity channel to a teammate while
retaining the local mask. Bearing adds Axinite angular moments. Short
reproduces Axinite short_mobile. Mixed uses all nearby footfalls
regardless of side, excluding self. Unmasked uses all nearby enemy steps
even with a friendly, a clean-separation oracle. Wide, tight vary range.
Bucket rounds step ages to 8-tick bins and noisy simulates event-wise
uncertainty in the 600-unit threshold with one fixed draw per emission.

After the primary analysis, isolate own and peer contributions.
Solo, peer and split hold the full activity block fixed and update
geometry with only the listener's positive pulses, only other allies'
pulses and available silences, or separate geometry updates. Personal
drops the shared step channel entirely and keeps the delayed gun buffer,
using just the helper's short step reports, own availability and local
geometry. Personal_count omits that geometry. Fresh uses the listener's
own -47..0 reports at impact, early uses -63..-32, now uses -31..0.
Fresh_rotate permutes bearings by one quadrant. Both uses separate
early and now blocks. All use the same current friendly state and gun
reports as before. Fresh counts, geometry and updated angle summaries
are additional to the 1100-unit step observations already in Buffer.

Toward means a sharp turn reducing angle >=20 to <=30 by +32.
Fire is any discharge by +64. Hit is personal firearm damage to
the injuring opponent. Safe adds survival, trade requires the shooter
gun-killing the wounded ally then this helper gun-killing that shooter
and surviving. Loss and hurt are personal death and opposing firearm
damage. Heads_up requires return damage and first shot at least 64
ticks later by that hit. Late requires return damage with first shot >=32 ticks after
decision by the hit. All unless specified stop at +128. Alerts use one
first crossing per round with highest score for ties, median lead to
event among correct, second counts at least a second early.
Before counts correct calls at least 64 ticks ahead of the first
helper discharge and the endpoint. Examples are retrospective. Choice picks
one eligible helper on each multi-helper wound with no future filters.
"""

import numpy as np
import pandas as pd
from axinitecue16 import direct, estimate_moment, evidence, landmarks
from epidotecue16 import angle, norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import cosine, sine
from onyxcue16 import alerts
from peonycue16 import slot
from tourmalinitecue16 import listener, pooled, routes
from zirconolitecue16 import compass, foundation, load, packets, partial_ridge, sources, support


def reports(t, c):
    # Use only historical data by the dispatch tick to reconstruct pulses.
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
    assert list(off) == [-64, -32, -16, -8, -1, 0]
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    step = raw[(raw[:, 5] == 3) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(step[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - step[pos, 1]
    ok = (age >= 0) & (age <= 63)
    # Correlated loss by emission. Keep all listeners under a shared
    # random threshold, even if the pulse is reused at another wound.
    radius = np.random.default_rng(2681).uniform(450, 750, len(step))[pos[ok]]
    src = step[pos[ok], 2]
    u, age = u[ok], age[ok]
    g = c["g"]
    n = t["size"][u]
    j = np.repeat(np.arange(len(u)), n)
    i = t["begin"][u[j]] + np.arange(len(j)) - (n.cumsum() - n)[j]
    assert np.all(g[i] == u[j])
    rec = c["j"][i]
    right = off.searchsorted(-age[j])
    left = right - 1
    alpha = ((-age[j] - off[left]) / (off[right] - off[left]))[:, None]

    def pos(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    delta = pos(src[j]) - pos(rec)
    dist = norm(delta)
    age = age[j]
    valid = (dist <= 1100) & (src[j] != rec)
    friend = (src[j] // 5) == (rec // 5)
    mask = np.zeros((len(g), 8), bool)
    m = valid & friend
    mask[i[m], age[m] // 8] = True
    open_ = valid & ~mask[i, age // 8]
    valid = valid & (age >= 16)
    assert (off[right[valid]] <= -16).all()
    keep = valid & ~mask[i, age // 8]
    assert not friend[keep].any()
    pose = c["p"][:, 2]
    code = ((angle(delta) - pose[i, 3] + 15) // 30).astype(int) % 12

    def pack(test, dt=age, code=code, pose=pose):
        a, b, k = np.unique(np.c_[i[test], dt[test], code[test]], axis=0).T
        return dict(i=a, age=b, sector=k, pose=pose)

    short = keep & (dist <= 600)
    cards = dict(
        near=pack(short),
        mixed=pack(valid & (dist <= 600)),
        unmasked=pack(valid & ~friend & (dist <= 600)),
        tight=pack(keep & (dist <= 450)),
        wide=pack(keep & (dist <= 750)),
        broad=pack(keep),
        bucket=pack(short, 8 * (age // 8) + 4),
        noisy=pack(keep & (dist <= radius[j])),
    )
    cards["shuffle"] = dict(cards["near"], i=t["wrong"][cards["near"]["i"]])
    local = {"personal": cards["near"]}
    recent = open_ & (dist <= 600)
    for name, start, end, ix in [("fresh", 0, 47, 5), ("early", 32, 63, 1), ("now", 0, 31, 5)]:
        use = recent & (age >= start) & (age <= end)
        assert (off[right[use]] <= -start).all()
        here = c["p"][:, ix]
        sec = ((angle(delta) - here[i, 3] + 15) // 30).astype(int) % 12
        local[name] = pack(use, code=sec, pose=here)
    return cards, mask, local


def activity(t, c, h, card):
    x = direct(t, c, h, card)
    count = x[:, 2]
    yes = count > 0
    recency = 1 - x[:, 6]
    peer = np.bincount(c["g"], weights=yes)[c["g"]] - yes
    repeated = count >= 2
    near = h["near"]
    side = cosine(h["rel"])
    approaching = norm(c["p"][:, 2, :2] - t["anchor"][c["g"], :2]) - norm(c["p"][:, 5, :2] - t["anchor"][c["g"], :2])
    team = x[:, [0, 1, 3, 4, 5, 7, 15, 16]]
    return (
        team,
        np.c_[
            team,
            count,
            yes,
            recency,
            repeated,
            peer > 0,
            yes * (peer > 0),
            yes * near,
            yes * side,
            yes * h["access"].sum(1),
            yes * approaching / 60,
            repeated * near,
        ],
        x[:, 8:15],
    )


def pulse(t, c, card, available, targets, variant, limit):
    # All pulse times come from at least one positive report.
    # Form presence/absence for each reporter, including silent peers.
    g = c["g"]
    i = card["i"]
    key, rev = np.unique(g[i] * 64 + card["age"], return_inverse=True)
    episode = key // 64
    n = t["size"][episode]
    ptr = n.cumsum() - n
    idx = np.repeat(np.arange(len(n)), n)
    slot0 = t["begin"][episode[idx]]
    helper = slot0 + np.arange(len(idx)) - ptr[idx]
    assert np.all(g[helper] == episode[idx])
    rec = ptr[rev] + i - t["begin"][g[i]]
    np.testing.assert_array_equal(helper[rec], i)
    active = np.zeros(len(idx), bool)
    active[rec] = True
    dt = key[idx] % 64
    silent = ~active & available[helper, dt // 8]
    if variant == "wrong":
        helper = t["wrong"][helper]
    if variant == "reverse":
        dt = 79 - dt
    left = (dt <= 32).astype(int)
    span = np.where(left == 0, 32, 16)
    # Listener position at a pulse interpolated between logged poses.
    alpha = ((64 // (1 + left) - dt) / span).astype("f")[:, None]
    pos = c["p"][helper, left, :3] * (1 - alpha) + c["p"][helper, left + 1, :3] * alpha
    # Weapons are sampled at eye level. Approximate speaker foot height
    # using the recipient's own standing/crouching offset.
    xyz = targets[g[helper]].copy()
    xyz[:, :, 2] = t["anchor"][g[helper], 2, None]
    diff = xyz - pos[:, None, :3]
    dist = norm(diff)
    uncertainty = (45 + dt * 1.6).astype("f")[:, None]
    reach = 1 / (1 + np.exp(((dist - limit) / uncertainty).clip(-30, 30)))
    if variant == "range":
        agree = np.ones_like(dist)
    else:
        center = card["pose"][helper[rec], 3] + card["sector"] * 30
        if variant == "rotate":
            center = center + 90
        ux = cosine(center).astype("f")[:, None]
        uy = sine(center).astype("f")[:, None]
        dx, dy = diff[rec, :, 0], diff[rec, :, 1]
        along = dx * ux + dy * uy
        cross = abs(dy * ux - dx * uy)
        width = np.maximum(0, cross - 0.27 * np.maximum(0, along))
        error = np.hypot(width, np.maximum(0, -along))
        quality = np.exp(-0.5 * (error / uncertainty[rec]) ** 2)
        # Up to several simultaneous possible anonymous bearings.
        agree = np.zeros_like(dist)
        np.maximum.at(agree, rec, quality)
    fit = np.where(active[:, None], reach * agree, 1.0)
    if variant != "positive":
        fit = np.where(silent[:, None], 1 - 0.85 * reach, fit)
    fit = np.log(0.07 + 0.93 * fit)
    if variant == "separate":
        others = np.add.reduceat(fit, ptr, axis=0)[idx] - fit
        with_peers = np.add.reduceat(active.astype(int), ptr)[idx] > active

        def part(logs, valid):
            x = np.zeros((len(g), targets.shape[1]), "f")
            key = helper[valid]
            take = np.argsort(key, kind="stable")
            who, first = np.unique(key[take], return_index=True)
            scale = np.sqrt(np.diff(np.r_[first, len(take)]))[:, None]
            x[who] = np.add.reduceat(np.log1p(4 * np.exp(0.75 * logs[valid][take])), first, axis=0) / scale
            return x

        return part(fit, active), part(others, with_peers)
    # Allow steps unrelated to the shooter. A single pulse contributes
    # at most log(5) before normalizing for repeated observations.
    support = np.log1p(4 * np.exp(0.75 * np.add.reduceat(fit, ptr, axis=0)))
    groups, first = np.unique(episode, return_index=True)
    point = np.zeros(targets.shape[:2], "f")
    point[groups] = np.add.reduceat(support, first, axis=0) / np.sqrt(np.diff(np.r_[first, len(support)])[:, None])
    return point


def targets(c, t):
    y = c["y"]
    hurt = landmarks(t, c)[:, 2]
    return dict(
        hit=y["hit"],
        toward=y["toward"],
        fire=c["shot"] <= 64,
        trade=y["trade"],
        safe=y["clean"],
        lost=c["lost"] <= 128,
        hurt=hurt,
        late=y["hit"] & (c["shot"] >= 32) & (c["shot"] <= c["hit"]),
        heads_up=y["hit"] & (c["shot"] >= 64) & (c["shot"] <= c["hit"]),
    )


def individual(t, c, card, mask, start, end, targets, rotate=False):
    # No step data from other listeners.
    helper = card["i"]
    age = card["age"]
    off = c["off"]
    right = off.searchsorted(-age)
    left = right - 1
    a = ((-age - off[left]) / (off[right] - off[left])).astype("f")[:, None]
    loc = c["p"][helper, left, :3] * (1 - a) + c["p"][helper, right, :3] * a
    xyz = targets[c["g"][helper]].copy()
    xyz[:, :, 2] = t["anchor"][c["g"][helper], 2, None]
    diff = xyz - loc[:, None, :3]
    dist = norm(diff)
    center = card["pose"][helper, 3] + card["sector"] * 30 + 90 * rotate
    ux = cosine(center).astype("f")[:, None]
    uy = sine(center).astype("f")[:, None]
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    along = dx * ux + dy * uy
    width = np.maximum(0, abs(dy * ux - dx * uy) - 0.27 * np.maximum(0, along))
    error = np.hypot(width, np.maximum(0, -along))
    sigma = (45 + age * 1.6).astype("f")[:, None]
    quality = np.exp(-0.5 * (error / sigma) ** 2) / (1 + np.exp(((dist - 600) / sigma).clip(-30, 30)))
    # Collapse multiple anonymous sectors on the same personal tick.
    pulse, reverse = np.unique(64 * helper + age, return_inverse=True)
    q = np.zeros((len(pulse), quality.shape[1]), "f")
    np.maximum.at(q, reverse, quality)
    ids, first = np.unique(pulse // 64, return_index=True)
    n = len(c["g"])
    logits = np.zeros((n, quality.shape[1]), "f")
    strength = np.log1p(4 * (0.07 + 0.93 * q) ** 0.75)
    count = np.bincount(pulse // 64, minlength=n)
    logits[ids] = np.add.reduceat(strength, first, axis=0) / np.sqrt(count[ids, None])
    m = mask[:, start:end]
    closest = np.full(n, 99)
    np.minimum.at(closest, helper, age)
    yes = count > 0
    near = c["near"]
    act = np.c_[m, m.sum(1), m.sum(1) * near, count, yes, count >= 2, closest / 100, yes * near, yes * cosine(c["rel"])]
    return act, logits


def train(t, c, cards, mask, y, personal):
    pack, _ = packets(t, c)
    z = routes(t, c)
    g = c["g"]
    prior, estimate = support(z, t)
    local = prior + listener(z, pack[0][0])
    solo = estimate(local)
    common, h = foundation(t, c, estimate(prior), solo)
    xy = sources(t)
    _, _, pose, _, memory = pack[16]
    observed = compass(xy[g], pose)
    any_gun = memory.any(1)
    others = np.bincount(g, weights=any_gun)[g] - any_gun
    init = local + pooled(t, listener(observed, memory))
    baseline = estimate(init)
    base = np.c_[common, others, others * h["near"], 2 * (baseline - solo)]
    model = partial_ridge(t, c, base, y)
    sets = {k: {} for k in t["folds"]}

    def fit(name, *terms):
        x = np.column_stack(terms)
        assert np.isfinite(x).all()
        for split, (p, _) in model(x, None).items():
            sets[split][name] = p.clip(0.0001, 0.9999)

    old = cards["near"]
    raw = direct(t, c, h, old)
    logits, sx, sy, _ = evidence(t, xy, old, 16, "mobile")
    mapped = init + logits[g]
    profile = estimate(mapped)
    step = 2 * (profile - baseline)
    shift = estimate_moment(mapped, sx, sy, g, c)
    drift = 4 * np.c_[shift, shift * h["near"][:, None], shift * profile[:, 5, None]]
    fit("buffer", np.zeros((len(g), 0)))
    fit("short", raw, step, drift)
    for name, expected in [("short", 0.03728777), ("buffer", 0.03742833)]:
        brier = ((sets["strict"][name][:, 0] - y[:, 0]) ** 2)[c["ok"]].mean()
        assert abs(brier - expected) < 1e-7, (name, brier)
    count = mask[:, 2:].sum(1)
    crew = np.add.reduceat(mask[:, 2:].astype(int), t["begin"], axis=0)[g]
    maskinfo = np.c_[
        count,
        mask[:, 2:],
        count * h["near"],
        count * h["front"],
        crew.mean(1),
        crew.max(1),
        crew.min(1),
        (crew == 0).sum(1),
    ]
    fit("mask", maskinfo)

    quiet = ~mask
    allavail = np.ones_like(mask)
    origin = np.c_[sine(c["target"]), cosine(c["target"])]
    bearings = {"buffer": baseline[:, :2], "short": profile[:, :2]}
    for key, card in cards.items():
        team, person, bearing = activity(t, c, h, card)
        radius = dict(tight=450, wide=750, broad=1100).get(key, 600)
        available = allavail if key in ("unmasked", "mixed") else quiet
        if key == "near":
            fit("team", maskinfo, team)
            fit("activity", maskinfo, person)
            fit("bearing", maskinfo, person, bearing)
            own, peer = pulse(t, c, card, available, xy, "separate", 600)
            one = 3 * (estimate(init + own) - baseline)
            rest = 3 * (estimate(init + peer) - baseline)
            fit("solo", maskinfo, person, one)
            fit("peer", maskinfo, person, rest)
            fit("split", maskinfo, person, one, rest)
            versions = ["profile", "positive", "range", "wrong", "reverse", "rotate"]
        else:
            fit(key + "_activity", maskinfo, person)
            if key == "shuffle":
                continue
            versions = [key]
        for variant in versions:
            weight = pulse(t, c, card, available, xy, variant, radius)
            estimate_new = estimate(init + weight[g])
            update = 3 * (estimate_new - baseline)
            fit(variant, maskinfo, person, update)
            bearings[variant] = estimate_new[:, :2]
        print(key, len(card["i"]), flush=True)
    both = []
    for name, start, end in [
        ("personal", 2, 8),
        ("early", 4, 8),
        ("now", 0, 4),
        ("fresh", 0, 6),
        ("fresh_rotate", 0, 6),
    ]:
        rotate = name == "fresh_rotate"
        card = personal["fresh" if rotate else name]
        act, weight = individual(t, c, card, mask, start, end, xy, rotate)
        if name == "personal":
            np.testing.assert_allclose(weight, own, atol=2e-5)
        upd = 3 * (estimate(init + weight) - baseline)
        if not rotate:
            fit(name + "_count", act)
        fit(name, act, upd)
        if name in ("early", "now"):
            both.extend([act, upd])
    fit("both", *both)
    return sets, bearings, origin


def score(t, c, cards, mask, y, tests, sets, bearings, origin, rows, personal):
    g = c["g"]
    ok = c["ok"]
    i = cards["near"]["i"]
    own = np.bincount(i, minlength=len(g)) > 0
    count = np.bincount(g, weights=own)[g]
    active = count > 0
    groups = dict(
        all=ok,
        heard=ok & own,
        remote=ok & ~own & active,
        solo=ok & (count == 1),
        many=ok & (count >= 2),
        silent=ok & ~active,
        unmasked=ok & (mask[:, 2:].sum(1) == 0),
    )

    def report(test, split, model, ref, subset, p, q, a):
        m = np.flatnonzero(groups[subset])
        loss = ((p[m] - a[m]) ** 2).sum(1)
        old = ((q[m] - a[m]) ** 2).sum(1)
        extra = {}
        if a.shape[1] == 1:
            extra.update(events=int(a[m].sum()), rate=a[m].mean(), expected=p[m].mean())
        rows.append(
            dict(
                test=test,
                split=split,
                model=model,
                ref=ref,
                subset=subset,
                n=len(m),
                wounds=len(np.unique(g[m])),
                err=loss.mean(),
                prev=old.mean(),
                gain=(old - loss).mean(),
                **extra,
                **stats(c["f"].iloc[m], old - loss),
            )
        )

    pairs = [
        ("profile", k)
        for k in ["activity", "buffer", "bearing", "short", "range", "wrong", "rotate", "reverse", "positive"]
    ]
    pairs.extend([("activity", k) for k in ["buffer", "mask", "team", "shuffle_activity", "mixed_activity"]])
    pairs.extend(
        [("team", "mask"), ("mask", "buffer"), ("short", "buffer"), ("bearing", "activity"), ("range", "activity")]
    )
    for key in ("mixed", "unmasked", "wide", "broad", "tight", "noisy", "bucket"):
        pairs.extend([(key, "profile"), (key, "buffer"), (key, key + "_activity")])
    pairs.extend(
        [
            ("profile", "solo"),
            ("profile", "peer"),
            ("solo", "activity"),
            ("peer", "activity"),
            ("split", "solo"),
            ("split", "profile"),
            ("personal", "solo"),
            ("personal", "profile"),
            ("fresh", "personal"),
            ("fresh", "profile"),
            ("fresh", "fresh_rotate"),
            ("both", "fresh"),
            ("both", "buffer"),
            ("now", "early"),
            ("fresh", "short"),
        ]
    )
    for key in ["personal", "fresh", "early", "now"]:
        pairs.extend([(key, key + "_count"), (key, "buffer")])
    for a, b in pairs:
        if a in bearings and b in bearings:
            report("direction", "fixed", a, b, "all", bearings[a], bearings[b], origin)
    for split, bank in sets.items():
        for a, b in pairs:
            for j, test in enumerate(tests):
                subs = ["all"]
                if (
                    split == "strict"
                    and test in ("hit", "trade", "safe")
                    and (a, b)
                    in (
                        ("profile", "activity"),
                        ("profile", "positive"),
                        ("activity", "mask"),
                        ("activity", "shuffle_activity"),
                        ("solo", "activity"),
                        ("peer", "activity"),
                        ("fresh", "fresh_rotate"),
                        ("fresh", "buffer"),
                    )
                ):
                    subs = groups
                for subset in subs:
                    report(test, split, a, b, subset, bank[a][:, [j]], bank[b][:, [j]], y[:, [j]])

    # Compare predicted helper selection with all future failures included.
    eligible = ok & (np.bincount(g, weights=ok)[g] >= 2)

    def take(p):
        order = np.lexsort((-p, g))
        idx = order[eligible[order]]
        return idx[np.unique(g[idx], return_index=True)[1]]

    for split, bank in sets.items():
        for j, test in enumerate(tests):
            if test not in ("hit", "toward", "trade", "lost", "safe"):
                continue
            for a, b in [
                ("profile", "activity"),
                ("activity", "buffer"),
                ("profile", "buffer"),
                ("profile", "wrong"),
                ("fresh", "buffer"),
                ("fresh", "profile"),
            ]:
                u, v = take(bank[a][:, j]), take(bank[b][:, j])
                assert (g[u] == g[v]).all()
                actual = y[u, j]
                prev = y[v, j]
                rows.append(
                    dict(
                        test="choose_" + test,
                        split=split,
                        model=a,
                        ref=b,
                        subset="all",
                        n=len(u),
                        changes=(u != v).sum(),
                        events=int(actual.sum()),
                        before=int(prev.sum()),
                        rate=actual.mean(),
                        expected=bank[a][u, j].mean(),
                        gain=(actual - prev).mean(),
                        **stats(c["f"].iloc[u], actual - prev),
                    )
                )
    bank = sets["strict"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    for test, lag, threshold in [
        ("hit", "hit", 0.3),
        ("trade", "killed", 0.10),
        ("lost", "lost", 0.15),
        ("safe", "hit", 0.25),
        ("heads_up", "hit", 0.08),
    ]:
        j = tests.index(test)
        for model in [
            "profile",
            "activity",
            "short",
            "buffer",
            "range",
            "wrong",
            "noisy",
            "mixed",
            "fresh",
            "personal",
            "both",
        ]:
            p = bank[model][:, j]
            take1 = alerts(z, 0, ok & (p >= threshold), p)
            good = take1[y[take1, j] > 0]
            rows.append(
                dict(
                    test="calls_" + test,
                    split="strict",
                    model=model,
                    subset="all",
                    n=len(take1),
                    events=len(good),
                    rate=len(good) / len(take1),
                    expected=p[take1].mean(),
                    threshold=threshold,
                    lead=np.median(c[lag][good]) / 64,
                    second=(c[lag][good] >= 64).sum(),
                    before=((c[lag][good] >= 64) & (c["shot"][good] >= 64) & (c["shot"][good] <= c[lag][good])).sum(),
                    **stats(c["f"].iloc[take1], y[take1, j]),
                )
            )

    for model, ref in [("profile", "activity"), ("fresh", "buffer")]:
        p = bank[model][:, 0]
        d = p - bank[ref][:, 0]
        at = alerts(z, 0, ok & (p >= 0.3), p)
        for name, use in [
            ("long", c["y"]["trade"] & (c["hit"] >= 64) & (c["shot"] >= 64)),
            ("miss", ~c["y"]["hit"]),
            ("safe", c["y"]["trade"]),
        ]:
            eligible = at[use[at]]
            if not len(eligible):
                continue
            k = eligible[np.argmax(d[eligible])]
            e = g[k]
            v = c["f"].iloc[k]
            card = personal["fresh"] if model == "fresh" else cards["near"]
            whom = card["i"]
            q = (whom == k) if model == "fresh" else (g[whom] == e)
            print(
                "EX",
                name,
                model,
                v.demo,
                v["round"],
                z["r"][k],
                z["tick"][k],
                "helper",
                slot(c["j"][k]),
                "shooter",
                slot(t["k"][e]),
                "friendly",
                slot(t["v"][e]),
                "p/ref",
                round(p[k], 4),
                round(p[k] - d[k], 4),
                "ages",
                list(zip([slot(a) for a in c["j"][whom[q]]], card["age"][q].tolist())),
                "turn fire hit fall kill lost",
                *(int(c[key][k]) for key in ["lead", "shot", "hit", "victim_fell", "killed", "lost"]),
                flush=True,
            )


def main():
    t, c = load()
    cards, mask, personal = reports(t, c)
    target = targets(c, t)
    y = np.column_stack(list(target.values())).astype(float)
    sets, bearings, origin = train(t, c, cards, mask, y, personal)
    rows = []
    score(t, c, cards, mask, y, list(target), sets, bearings, origin, rows, personal)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthitecue.csv", index=False, float_format="%.9f")
    print(
        df.loc[
            (df.test == "hit") & (df.subset == "all") & (df.split == "strict") & (df.model == "profile"),
            ["model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

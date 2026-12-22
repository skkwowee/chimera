"""Andalusite. Is a close gun pulse useful at sub-125 ms resolution?

Impact landmark, no filtering on future survival or engagement. Use
Labradorite's 26,280 helper opportunities. The friend was just hurt,
each potential helper has not fired or taken damage in -31..0 and
has no estimated current enemy screen. Assume live teammate telemetry,
not a reconstruction of player knowledge. Main input is an anonymous
pulse stream, one bit per tick, with no new bearings, emitter identity
or exact range. Keep the usual broad bearings, motion, context and
250 ms delayed other-helper gun buffer identical across comparisons.
Detect nearby pulses within a nominal 600 units. Interpolate demos
with pose endpoints no later than impact. No new rays or game data.

Primary before scoring. Compare Exact vs Packet for a useful delayed
response. First personal firearm discharge in ticks 32..96 followed
by gun HP to the wound shooter at that tick or later through +128 or
round end. Earlier or later first shots and all failures to respond,
including death before response, count as misses. Strict held team+event+map Brier, positive gain is lower
loss. Packet knows pulse counts in each of six 8-tick bins (-47..0),
burst and proximity context. Exact adds within-bin time and rhythm.
No direction tied to any of the new pulses. Teams and maps re-fit on
the same development examples. Series bootstrap fixes forecasts.
Other endpoints, controls and examples are exploratory. Closed reserves.

Wide and Close use identical rules at 2000 and 600 units respectively.
Standard masking suppresses the full eight-tick bin if a different
friendly fires within 2000 units there. Tight instead masks within a
single tick on either side of a nearby friendly discharge through
impact. Carry masks the previous bin as well as the current, meaning
a friendly discharge mutes the present and next bin. Mixed keeps all
nearby shots, including friendlies. Friendly receives only friendly
pulses. Separate sees two streams of anonymous unclassified reports
and friendly pulses, never operator identity. None is measured audio.
Observed friend-relative range, source radius and clocks are idealized.
There are no acoustic attenuation, latency or intent labels.

Exploratory after the timing test. Pulse reduces Mixed to one bit.
It is set when anyone else fires within 600 units exactly on the
injury tick. Interact that bit with the same motion and broad beliefs.
Band uses the closest report at three nested radii 350, 600 and 900.
Window allows any such report in -7..0. Short accepts -2..0. Earlier
uses -8..-1 instead. Other reassigns the bit to a teammate. Damped
randomly drops one fifth, perturbs the threshold by up to 150 units
and accepts -2..0. Single seed, sensitivity only. Control Pulse_off
compares against a random tick of the last eight before impact.
Range, Full and Dropper are spectator diagnostics ONLY. Range uses the hidden
actual attacker's distance at impact <=600 and Full also sees Pulse.
Dropper deletes gun emissions by the actual shooter at impact.
These controls test whether Pulse mostly measures shooter proximity.
Between and Within rows decompose Brier into squared mean error per
wound and squared deviation around that wound's mean error. Both keep
the original helper weighting. Wounds with a single qualifying helper
contribute zero to Within.
Marked subtracts shots at ticks with a friendly within 600 units.
For Same rows, compare the highest-scored helper at the first wound
per round where either model reaches the threshold. Here Gain is the
change in correct-call rate on identical clocks, Prior counts reference
successes. Elsewhere positive gain means lower Brier. Use the unchanged
primary score above for inference.

Packet preserves occupancy and number of distinct ticks. The timing
block uses exact latest age and span, inter-shot intervals and proximity
to impact. Impact adds a tick-zero flag and interactions with prior shots and context.
Offset randomly circular-shifts pulses within each eight-tick bin by
1..7 ticks for a helper and retains every count. Peer substitutes the
next living helper's timing while retaining the actual helper's coarse
packet. Copy substitutes both packet and timing. Delay drops the most
recent pulse tick(s) from the extra near stream only. Jitter moves each
event by up to two ticks with clamping. Reference clocks and broad
bearings remain unchanged. Shadow uses exact broad timing and coarse
near counts. Joint adds exact near timing. No tuning or scoring on
unseen reserves.

Turn means a first >=25-degree yaw excursion by +32. Face is the
subset reducing error to the original shooter's frozen bearing by
>=20 degrees to <=30 degrees before first discharge. A shot need not
be aimed at the wound shooter. First requires a shot in +32..96,
Second any first shot in +64..128. Hit is damage by +128. Safe
also needs helper survival, Trade requires the attacker's gun kill
of the victim, followed by the helper's gun kill of the attacker
and helper survival to +128 or round end. Later additionally requires
no helper shot before +64 and a first shot by the trade. Loss is
helper death and Win scores the wounded side. Display one call per
round per threshold, earliest qualifying wound, strongest qualifying
helper. Median seconds and counts are among correct calls. Examples
use one-based player slots. These are associations for spectators.
"""

import numpy as np
import pandas as pd
from epidotecue16 import norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import wrap
from onyxcue16 import alerts
from peonycue16 import slot
from tourmalinitecue16 import listener, pooled, routes
from zirconolitecue16 import compass, foundation, load, packets, partial_ridge, sources, support


def stream(t, c):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
        assert off[0] == -64 and off[-1] == 0
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    ev = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - ev[pos, 1]
    ok = (age >= 0) & (age <= 55)
    src = ev[pos[ok], 2]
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

    def at(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    radius = norm(at(src[j]) - at(rec))
    dt = age[j]
    friend = (src[j] // 5) == (rec // 5)
    other = src[j] != rec

    def observed(m):
        flag = np.zeros((len(g), 56), bool)
        valid = m & other
        flag[i[valid], dt[valid]] = 1
        return flag

    heard = observed(radius <= 2000)
    near = observed(radius <= 600)
    ally = observed(friend & (radius <= 2000))
    local = observed(friend & (radius <= 600))
    bins = ally.reshape(len(g), 7, 8).any(2)
    active = np.repeat(~bins[:, :6], 8, axis=1)
    carry = active & np.repeat(~bins[:, 1:], 8, axis=1)
    tight = ~(ally[:, :48] | ally[:, 1:49])
    tight[:, 1:] &= ~ally[:, :47]
    wide = heard[:, :48] & active
    np.testing.assert_array_equal(wide[:, :32].reshape(len(g), 4, 8).any(2), c["audio"][:, 1].any(2))
    close = near[:, :48] & active
    assert close[c["ok"]].any(1).sum() == 2153
    assert (close <= wide).all()
    assert (carry <= active).all() and not (tight & ally[:, :48]).any()
    # The actual attacker is restricted to explicitly marked diagnostics.
    shooter = observed((src[j] == t["k"][u[j]]) & (radius <= 600))[:, :48]
    positions = x[g, -1, t["k"][g], :3] - x[g, -1, c["j"], :3]
    c["range"] = norm(positions) <= 600
    # Minimum at each timestamp, including friendly gunfire.
    close_by = np.full((len(g), 56), np.inf)
    np.minimum.at(close_by, (i[other], dt[other]), radius[other])
    np.testing.assert_array_equal(near, close_by <= 600)
    c["distance"] = close_by[:, :48]
    c["attacker"] = shooter[:, 0]
    c["dropped"] = observed((src[j] != t["k"][u[j]]) & (radius <= 600))[:, 0]
    np.testing.assert_array_equal(shooter[:, 0] | c["dropped"], near[:, 0])
    c["obscured"] = shooter[:, 0] & ~active[:, 0]
    c["wide"] = wide
    return dict(
        close=close,
        wide=wide,
        tight=near[:, :48] & tight,
        carry=near[:, :48] & carry,
        mixed=near[:, :48],
        friendly=local[:, :48],
        background=ally[:, :48],
    )


def labels(c):
    y = c["y"]
    first = (c["shot"] >= 32) & (c["shot"] <= 96)
    second = (c["shot"] >= 64) & (c["shot"] <= 128)
    useful = first & y["hit"] & (c["shot"] <= c["hit"])
    face = y["toward"] & (c["lead"] < c["shot"])
    return dict(
        useful=useful,
        first=first,
        second=second,
        turn=c["lead"] <= 32,
        face=face,
        turn_fire=face & first,
        hit=y["hit"],
        safe=y["clean"],
        trade=y["trade"],
        later=y["trade"] & second & (c["shot"] <= c["killed"]),
        loss=c["lost"] <= 128,
        win=y["win"],
    )


def foundation_block(t, c):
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
    base = estimate(local + pooled(t, listener(observed, memory)))
    shared = np.c_[common, others, others * h["near"], 2 * (base - solo)]
    # Interact timestamps with the same own motion and broad beliefs.
    x = c["p"][:, 5]
    old = c["p"][:, 3]
    motion = norm(x[:, :2] - old[:, :2]) / 30
    still = abs(wrap(x[:, 3] - old[:, 3])) <= 3
    ready = (x[:, 14] <= 0) & (x[:, 9] == 0) & (x[:, 8] > 0)
    ctx = np.c_[
        h["near"], base[:, 1], base[:, 4], base[:, 5], base[:, 9], base[:, 11], motion, still, ready, h["front"]
    ]
    return shared, ctx


def packet(p, ctx):
    n = len(p)
    nbin = p.reshape(n, 6, 8).sum(2)
    occupied = nbin > 0
    count = nbin.sum(1)
    active = count > 0
    recent = occupied[:, 0]
    earlier = occupied[:, 1:].any(1)
    b = np.arange(6)
    start = np.where(occupied, b, 0).max(1)
    end = np.where(occupied, b, 6).min(1)
    both = earlier & recent
    return np.c_[
        nbin,
        occupied,
        active,
        count,
        count > 1,
        count > 2,
        earlier,
        both,
        recent,
        start / 6,
        end / 6,
        np.maximum(start - end, 0) / 6,
        ctx * active[:, None],
        ctx * recent[:, None],
    ]


def timing(p, ctx):
    # The exact input is restricted to timing summaries. No additional
    # relative direction or frequency-dependent shooter identities.
    now = p[:, 0]
    prior = p[:, 1:].any(1)
    at = np.arange(48)
    last = np.where(p, at, 48).min(1)
    first = np.where(p, at, 0).max(1)
    delta = np.where(p[:, 1:], at[1:], 48).min(1)
    count = p.sum(1)
    recent = last <= 3
    span = np.maximum(first - last, 0)
    beat = np.column_stack([(p[:, d:] & p[:, :-d]).any(1) for d in range(1, 14)])
    prompt = np.c_[now, now & prior, now & ~prior, ctx * now[:, None]]
    detail = np.c_[
        last / 48,
        first / 48,
        delta / 48,
        span / 48,
        np.exp(-last / 5),
        np.exp(-delta / 8),
        recent,
        now & (delta <= 7),
        now & (delta >= 11) & prior,
        (count > 1) & (span <= 8),
        beat[:, :4].any(1),
        beat[:, 4:8].any(1),
        beat[:, 8:].any(1),
        now & beat[:, 4:8].any(1),
        recent[:, None] * ctx,
    ]
    return prompt, detail


def fit(t, c, streams, truth):
    common, ctx = foundation_block(t, c)
    z = streams
    a = z["close"]
    n = len(a)
    clock = np.arange(48)
    col = np.arange(n)[:, None]
    rng = np.random.default_rng(66411)
    offset = clock // 8 * 8 + (clock + rng.integers(1, 8, size=(n, 1))) % 8
    z["offset"] = a[col, offset]
    np.testing.assert_array_equal(packet(a, ctx), packet(z["offset"], ctx))
    u, d = np.where(a)
    jiggle = np.zeros_like(a)
    jiggle[u, (d + rng.integers(-2, 3, size=len(u))).clip(0, 47)] = True
    z["jitter"] = jiggle
    z["delay"] = a & (clock >= 1)
    z["quarter"] = a & (clock >= 16)
    # Reassign a different living teammate's report at this exact wound.
    assert np.all(t["wrong"][c["ok"]] != np.flatnonzero(c["ok"]))
    z["copy"] = a[t["wrong"]]
    x = {k: packet(p, ctx) for k, p in z.items()}
    pulse = {k: timing(p, ctx) for k, p in z.items()}
    # Every comparison retains the standard 2k sector baseline.
    model = partial_ridge(t, c, common, truth)
    sets = {k: {} for k in t["folds"]}

    def add(name, *parts):
        block = np.column_stack(parts)
        assert np.isfinite(block).all()
        for split, (p, _) in model(block, None).items():
            sets[split][name] = p.clip(0.0001, 0.9999)

    add("buffer", np.empty((n, 0)))
    add("packet", x["close"])
    add("impact", x["close"], pulse["close"][0])
    add("detail", x["close"], pulse["close"][1])
    for k in ("close", "wide", "copy", "jitter", "delay", "quarter", "carry", "mixed", "friendly", "tight", "offset"):
        add("exact" if k == "close" else k, x[k], *pulse[k])
    add("peer", x["close"], *pulse["copy"])
    add("wide_packet", x["wide"])
    add("shadow", x["wide"], *pulse["wide"], x["close"])
    add("joint", x["wide"], *pulse["wide"], x["close"], *pulse["close"])
    add("tight_packet", x["tight"])
    add("mixed_packet", x["mixed"])
    add("separate", x["mixed"], *pulse["mixed"], x["friendly"], *pulse["friendly"])
    add("mixer", x["close"], *pulse["close"], x["friendly"], *pulse["friendly"])
    add("scene", x["background"], *pulse["background"])
    mixed = z["mixed"]
    short = mixed[:, :3].any(1)
    window = mixed[:, :8].any(1)
    now = mixed[:, 0]

    def feature(m):
        return np.c_[m, ctx * m[:, None]]

    distance = c["distance"]
    damped = (distance[:, :3] <= rng.uniform(450, 750, (n, 3))) & (rng.random((n, 3)) > 0.2)
    c["damp"] = damped.any(1)
    bits = dict(
        pulse=now,
        other=now[t["wrong"]],
        window=window,
        short=short,
        earlier=mixed[:, 1:9].any(1),
        damped=c["damp"],
        range=c["range"],
        dropper=c["dropped"],
        pulse_off=mixed[np.arange(n), rng.integers(1, 9, n)],
        marked=now & ~z["friendly"][:, 0],
    )
    for name, m in bits.items():
        add(name, feature(m))
    add("full", feature(c["range"]), feature(now))
    add("band", *[feature(distance[:, 0] <= r) for r in (350, 600, 900)])
    add("coarse", x["mixed"], feature(now))
    for split, bank in sets.items():
        if split == "strict":
            loss = ((bank["buffer"] - truth)[c["ok"]] ** 2).mean(0)
            assert abs(loss[6] - 0.03742833) < 1e-6
    return sets


def score(t, c, z, bank, y, tests):
    f = c["f"]
    g = c["g"]
    ok = c["ok"]
    groups = dict(
        all=ok,
        close=ok & z["close"].any(1),
        impact=ok & z["close"][:, 0],
        prior=ok & z["close"][:, 1:].any(1) & ~z["close"][:, 0],
        wide=ok & z["wide"][:, 0],
        masked=ok & c["obscured"],
        overlap=ok & z["mixed"][:, 0] & ~z["close"][:, 0],
        ally=ok & z["friendly"][:, :8].any(1),
        recovered=ok & z["tight"][:, 0] & ~z["close"][:, 0],
        quiet=ok & ~z["wide"].any(1),
        unseen=ok & c["clear"],
        still=ok & c["still"],
    )
    groups["ongoing"] = groups["impact"] & z["close"][:, 1:].any(1)
    groups["first"] = groups["impact"] & ~z["close"][:, 1:].any(1)
    groups["different"] = ok & (z["copy"][:, 0] != z["close"][:, 0])
    groups["pulse"] = ok & z["mixed"][:, 0]
    groups["hidden"] = ok & c["range"]
    groups["off"] = groups["pulse"] & ~c["range"]
    groups["loud"] = ok & c["attacker"]
    groups["no_mark"] = groups["pulse"] & ~c["attacker"]
    groups["residual"] = ok & c["dropped"]
    groups["not_heard"] = groups["hidden"] & ~z["mixed"][:, 0]
    pairs = [
        ("exact", b)
        for b in [
            "packet",
            "impact",
            "detail",
            "buffer",
            "offset",
            "copy",
            "peer",
            "jitter",
            "delay",
            "quarter",
            "wide",
            "carry",
            "tight",
            "mixed",
            "friendly",
        ]
    ]
    pairs.extend(
        [
            ("packet", "buffer"),
            ("impact", "packet"),
            ("wide", "wide_packet"),
            ("joint", "shadow"),
            ("joint", "exact"),
            ("tight", "tight_packet"),
            ("mixed", "mixed_packet"),
            ("mixed", "buffer"),
            ("tight", "buffer"),
            ("separate", "mixed"),
            ("separate", "exact"),
            ("mixer", "exact"),
            ("scene", "buffer"),
            ("friendly", "buffer"),
            ("copy", "buffer"),
            ("carry", "buffer"),
        ]
    )
    pairs.extend(
        [
            ("pulse", k)
            for k in [
                "buffer",
                "window",
                "earlier",
                "pulse_off",
                "other",
                "mixed",
                "exact",
                "short",
                "marked",
                "range",
                "tight",
            ]
        ]
    )
    pairs.extend(
        [
            ("band", "pulse"),
            ("band", "buffer"),
            ("full", "range"),
            ("dropper", "buffer"),
            ("pulse", "dropper"),
            ("wide", "buffer"),
            ("wide_packet", "buffer"),
            ("damped", "buffer"),
            ("short", "buffer"),
            ("coarse", "mixed_packet"),
            ("mixed", "coarse"),
        ]
    )
    targets = ["useful", "first", "hit", "trade", "turn", "win", "face", "later", "loss"]
    rows = []

    def loss(q, a):
        return np.where(a, -np.log(q), -np.log1p(-q))

    for split, sub in bank.items():
        losses = {k: (v - y) ** 2 for k, v in sub.items()}
        valid = {q: np.flatnonzero(m) for q, m in groups.items()}
        for a, b in pairs:
            menu = ["all"]
            if split == "strict" and (a, b) in {
                ("exact", "packet"),
                ("exact", "buffer"),
                ("tight", "buffer"),
                ("mixed", "buffer"),
                ("pulse", "buffer"),
                ("pulse", "range"),
            }:
                menu = groups
            for j, key in enumerate(tests):
                if key not in {"useful", "hit", "trade", "win"} and (a, b) not in {
                    ("exact", "packet"),
                    ("exact", "buffer"),
                    ("joint", "shadow"),
                    ("mixed", "buffer"),
                    ("tight", "buffer"),
                    ("pulse", "buffer"),
                    ("band", "buffer"),
                    ("damped", "buffer"),
                    ("full", "range"),
                    ("dropper", "buffer"),
                    ("wide", "buffer"),
                }:
                    continue
                if key not in targets and (a, b) not in {
                    ("exact", "packet"),
                    ("exact", "buffer"),
                    ("joint", "shadow"),
                    ("mixed", "buffer"),
                    ("tight", "buffer"),
                    ("pulse", "buffer"),
                    ("band", "buffer"),
                    ("damped", "buffer"),
                }:
                    continue
                for q in menu:
                    if q != "all" and key not in {"useful", "hit", "trade"}:
                        continue
                    ids = valid[q]
                    if len(ids) < 25:
                        continue
                    err = losses[a][ids, j]
                    prev = losses[b][ids, j]
                    p = sub[a][ids, j]
                    ref = sub[b][ids, j]
                    yy = y[ids, j]
                    rows.append(
                        dict(
                            test=key,
                            model=a,
                            ref=b,
                            subset=q,
                            split=split,
                            n=len(ids),
                            events=int(yy.sum()),
                            wounds=len(np.unique(g[ids])),
                            rate=yy.mean(),
                            expected=p.mean(),
                            err=err.mean(),
                            prev=prev.mean(),
                            gain=(prev - err).mean(),
                            nll_gain=(loss(ref, yy) - loss(p, yy)).mean(),
                            **stats(f.iloc[ids], prev - err),
                        )
                    )
    # Decompose the same helper-level score, without changing the
    # forecast set or inferring role allocation from altered coverage.
    ids = np.flatnonzero(ok)
    u = g[ids]
    nt = np.bincount(u)[u]
    for split, sub in bank.items():
        for a, b in [("pulse", "buffer"), ("exact", "packet"), ("pulse", "range")]:
            for key in ["useful", "hit", "trade", "win", "face"]:
                j = tests.index(key)

                def components(model, j=j, sub=sub):
                    residual = sub[model][ids, j] - y[ids, j]
                    center = np.bincount(u, weights=residual)[u] / nt
                    parts = np.c_[center**2, (residual - center) ** 2]
                    np.testing.assert_allclose(parts.mean(0).sum(), (residual**2).mean())
                    return parts.T

                for part, err, prev in zip(["between", "within"], components(a), components(b), strict=True):
                    rows.append(
                        dict(
                            test=key,
                            split=split,
                            model=a,
                            ref=b,
                            subset=part,
                            n=len(ids),
                            wounds=len(np.unique(u)),
                            err=err.mean(),
                            prev=prev.mean(),
                            gain=(prev - err).mean(),
                            **stats(f.iloc[ids], prev - err),
                        )
                    )
    # First alert per round. All late events include early or unrelated
    # discharges as negatives when the endpoint requires delayed firing.
    clock = dict(r=t["r"][g], tick=t["tick"][g])
    for key, levels in dict(
        useful=[0.10, 0.15], first=[0.40], hit=[0.3], trade=[0.10], face=[0.18], later=[0.04]
    ).items():
        j = tests.index(key)
        due = dict(hit="hit", trade="killed", later="killed", face="lead").get(key, "shot")
        for model in ["buffer", "packet", "exact", "mixed", "tight", "separate", "pulse", "damped", "band"]:
            p = bank["strict"][model][:, j]
            for level in levels:
                ks = alerts(clock, 0, ok & (p >= level), p)
                if len(ks) < 10:
                    continue
                good = ks[y[ks, j] > 0]
                lead = c[due][good] / 64.0
                shots = c["shot"][good]
                rows.append(
                    dict(
                        test="calls_" + key,
                        model=model,
                        split="strict",
                        subset="all",
                        n=len(ks),
                        threshold=level,
                        events=len(good),
                        rate=len(good) / len(ks),
                        expected=p[ks].mean(),
                        lead=np.median(lead) if len(good) else np.nan,
                        half=((shots >= 32) & (shots <= 128)).sum(),
                        second=((shots >= 64) & (shots <= 128)).sum(),
                        **stats(f.iloc[ks], y[ks, j]),
                    )
                )
    # Same wound per round under a symmetric gate. Both policies are
    # forced to name their highest-scored eligible player at that wound.
    # Scores here are correct-call rate differences, not squared losses.
    strict = bank["strict"]
    for test, cut in [("useful", 0.15), ("trade", 0.1), ("hit", 0.30), ("first", 0.40)]:
        j = tests.index(test)
        for arm, base in [
            ("exact", "packet"),
            ("pulse", "buffer"),
            ("tight", "buffer"),
            ("mixed", "mixed_packet"),
            ("band", "pulse"),
        ]:
            p = strict[arm][:, j]
            v = strict[base][:, j]
            both = np.maximum(p, v)
            chosen = alerts(clock, 0, ok & (both >= cut), both)

            def best(score, chosen=chosen):
                order = np.lexsort((-score, g))
                order = order[ok[order]]
                _, first = np.unique(g[order], return_index=True)
                choice = np.full(len(t["r"]), -1, int)
                choice[g[order[first]]] = order[first]
                return choice[g[chosen]]

            who = best(p)
            other = best(v)
            assert (who >= 0).all() and (other >= 0).all()
            assert np.array_equal(g[who], g[other])
            ans = y[who, j]
            prior = y[other, j]
            selected = ans > 0
            hit = who[selected]
            rows.append(
                dict(
                    test="same_" + test,
                    subset="all",
                    split="strict",
                    model=arm,
                    ref=base,
                    n=len(who),
                    threshold=cut,
                    rate=ans.mean(),
                    events=ans.sum(),
                    expected=p[who].mean(),
                    changes=(who != other).sum(),
                    prior=prior.sum(),
                    gain=(ans - prior).mean(),
                    second=((c["shot"][hit] >= 64) & (c["shot"][hit] <= 128)).sum(),
                    **stats(f.iloc[who], ans - prior),
                )
            )
    # These are illustrative, not independent tests.
    for test, arm, ref, cut in [
        ("useful", "exact", "packet", 0.08),
        ("hit", "mixed", "buffer", 0.22),
        ("trade", "tight", "exact", 0.10),
        ("useful", "pulse", "window", 0.15),
        ("trade", "pulse", "buffer", 0.10),
    ]:
        j = tests.index(test)
        p = bank["strict"][arm][:, j]
        v = bank["strict"][ref][:, j]
        called = alerts(clock, 0, ok & (p >= cut), p)
        for typ, m in [("good", y[:, j] > 0), ("late", (c["shot"] >= 64) & (y[:, j] > 0)), ("miss", y[:, j] == 0)]:
            sub = called[m[called]]
            if not len(sub):
                continue
            k = sub[np.argmax((p - v)[sub])]
            u = g[k]
            row = f.iloc[k]
            print(
                "EX",
                test,
                arm,
                typ,
                row.demo,
                row["round"],
                t["r"][u],
                t["tick"][u],
                slot(c["j"][k]),
                slot(t["k"][u]),
                slot(t["v"][u]),
                p[k].round(4),
                v[k].round(4),
                "ages close tight mixed friendly",
                *(np.flatnonzero(z[key][k]).tolist() for key in ["close", "tight", "mixed", "friendly"]),
                "shot hit fall kill lost",
                *(int(c[b][k]) for b in ["shot", "hit", "victim_fell", "killed", "lost"]),
                flush=True,
            )
    return pd.DataFrame(rows)


def main():
    t, c = load()
    z = stream(t, c)
    names = labels(c)
    y = np.column_stack(list(names.values())).astype(float)
    ok = c["ok"]
    print("labels", {k: int(v[ok].sum()) for k, v in names.items()}, flush=True)
    print("reports", {k: int(v[ok, 0].sum()) for k, v in z.items()}, flush=True)
    bank = fit(t, c, z, y)
    for k in ["buffer", "packet", "exact", "tight", "pulse", "band", "range", "damped"]:
        v = bank["strict"][k]
        print(k, ((v[ok] - y[ok]) ** 2).mean(0).round(7).tolist(), flush=True)
    table = score(t, c, z, bank, y, list(names))
    table.to_csv(OUT / "andalusitecue.csv", index=False, float_format="%.9f")
    filt = (
        (table.split == "strict")
        & (table.subset == "all")
        & (table.err.notna())
        & (table.model == "exact")
        & (table.ref == "packet")
    )
    print(table.loc[filt, ["test", "err", "prev", "gain", "series_low", "series_high"]].to_string(index=False))


if __name__ == "__main__":
    main()

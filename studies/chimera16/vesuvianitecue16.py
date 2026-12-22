"""Vesuvianite. Does a nearby gun sector add independent information?

Same 26,280 eligible quiet helpers at 8,977 preplant wounds as Scapolite.
All forecasts at impact, no future survival, response or exposure filter.
Strict holds out both teams, event and map. Teams and Maps re-fit on
overlapping development data. Series resampling fixes predictions.
Primary set before scoring. Strict Brier for gun damage by this helper
to the injuring opponent in 128 ticks or earlier round end. Link vs
Gate. Both have the 250 ms delayed friendly gun buffer and current
own observations. Both receive identical times of in-range reports
through impact. Only Link can associate each report's sector with
proximity beyond the proxy below. Score all records, not only cases
with a near report or a conflict. Gains mean lower Brier.

Simulate a 600-unit proximity threshold, a privileged range hint, and
30-degree yaw sectors. Each 8-tick bin with nearby friendly fire other
than self within 2000 units is discarded. At each tick with at least one
near report on -47..0, Gate reuses ALL ordinary 2000-unit sectors seen
in the same 8-tick bin. Sync uses that tick's broad sectors, Link the
sector(s) from the short radius alone. If there is one broad bearing these
must match exactly. Do not use sender identities or measured distance in
the forecasts. The original wound forecast was already using a personal
broad gun channel, though compressed for earlier bins. Gate allows all
six bins. Burst and overlapping angle diagnostics are not evidence
about hearing, attention, communication, effective advice or causality.

Secondary controls. Presence receives the times plus radial evidence
only, Count lacks radial evidence. Context expands Presence with prior
helper alignment, shot access, prior movement and readiness interactions.
Gated and Linked add the corresponding directional updates to Context.
Shift moves the broad sector selection 8 ticks earlier if available,
else falls back to the same bin. Rotate moves it 90 degrees. Aim uses
the helper's estimated prior belief of gun location and a binary flag
for a short report. Focus adds interactions of proximity with likely
sight, angular position and readiness from the original gun forecast.
These models cannot observe fresh directional labels except through
the original broad gun input. Movement interactions refer to sampled
trajectory, not actual future movement.

Stress expands friendly masking to the preceding and same 8-tick
bin, drops one in five reports, reduces the wound-range threshold by
20 percent when an ear-to-muzzle ray is blocked and varies the threshold
uniformly over 450..750. It rounds times to bin centers and shifts
half the sectors by one 30-degree sector.
Matched controls always use identical emitted pulse times. Approx only
degrades timestamps, threshold, bearings and omissions. Occlusion
retains hard masks without jitter. Prior removes tick-zero range flags.
Use one fixed noise draw, not an acoustics calibration.

After the initial ridge comparison, test compact logistic models with
14 L-BFGS iterations, training-fold standardization and L2 penalty 40.
These are bounded fits. Scores are direct, not stacked or constrained
across outcomes. Small retains personal and friendly state and the
broad gun belief. Odds adds near timing and revised geometry. Compact
targets are hit, trade, late_trade and wait_trade. No other endpoint
uses these models. Plan_trade adds a requirement to Late_trade that
the victim fall at least 16 ticks after impact and the helper not
fire before the victim falls. Origin uses squared sine/cosine error.

All times are ticks at 64 Hz from the injury. Hold and Pay are hits with
initial alignment or new centering per Scapolite. Trade requires the
wounded player gun-killed by the shooter, then that shooter gun-killed by
the helper, with helper surviving through +128 or end. Late_trade needs
the trade kill >=64 ticks ahead. Wait_trade also requires no helper shot
before +64. Late requires a hit without first firing before +64. Early
trades and all misses stay in the denominator. Alerts are first per round
per threshold breaking ties by higher score. Median lead and counts of
at least a second to the event or to first shot are among successes.
Examples are retrospective and use one-based player slots. Secondary
tests and controls are exploratory. Neither held reserve was used.
"""

import numpy as np
import pandas as pd
from anorthitecue16 import individual
from epidotecue16 import angle, norm
from garnetcue16 import stats
from hematitecue16 import mesh_for
from history16 import OUT
from labradoritecue16 import cosine, sine, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from scapolitecue16 import effects, sector
from sight16 import clear
from tourmalinitecue16 import listener, pooled, routes
from zirconolitecue16 import compass, foundation, load, packets, partial_ridge, sources, support


def prepare(t, c):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e]
        off = a["off"]
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    # Construct step and gun observations only through impact.
    ev = raw[((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1))) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - ev[pos, 1]
    ok = (age >= 0) & (age <= 55)
    src = ev[pos[ok], 2]
    foot = ev[pos[ok], 5] == 3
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
    assert (off[right] <= 0).all()

    def at(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    origin = at(rec)
    delta = at(src[j]) - origin
    radius = norm(delta)
    dt = age[j]
    friend = (src[j] // 5) == (rec // 5)
    own = src[j] == rec
    friendly = foot[j] & friend & ~own & (radius <= 1100)
    mask = np.zeros((len(g), 8), bool)
    mask[i[friendly], dt[friendly] // 8] = True

    friendfire = (~foot[j]) & friend & ~own & (radius <= 2000)
    muted = np.zeros_like(mask)
    muted[i[friendfire], dt[friendfire] // 8] = True
    valid = (~foot[j]) & ~own & (dt < 48) & (radius <= 2000) & ~muted[i, dt // 8]
    assert not friend[valid].any()
    at = i[valid]
    age = dt[valid]
    r = radius[valid]
    beta = ((angle(delta[valid]) - c["yaw"][at] + 15) // 30).astype(int) % 12
    bins = np.zeros((len(g), 6, 12), bool)
    bins[at, age // 8, beta] = True
    np.testing.assert_array_equal(bins[:, :4], c["audio"][:, 1])
    same = src[j][valid] == t["k"][g[at]]

    # Sender identities are used only for attribution diagnostics.
    def yes(m):
        return np.bincount(at[m], minlength=len(g)) > 0

    close = r <= 600
    open_ = np.zeros(len(r), bool)
    p1 = origin[valid].copy()
    p2 = p1 + delta[valid]
    p1[:, 2] += 56
    p2[:, 2] += 52
    arenas = c["f"]["map"].to_numpy()[at]
    for arena in np.unique(arenas):
        scene, mesh, tri = mesh_for(arena)
        rows = np.flatnonzero((arenas == arena) & (r <= 750))
        open_[rows] = clear(scene, p1[rows], p2[rows])
        del scene, mesh, tri
    active = ~muted[at, age // 8 + 1]
    factor = np.where(open_, 1.0, 0.8)
    rng = np.random.default_rng(1321)
    rmax = rng.uniform(450, 750, len(at))
    keep = rng.random(len(at)) > 0.2
    fuzzy = (beta + rng.choice([-1, 0, 1], size=len(at), p=[0.25, 0.5, 0.25])) % 12
    burst = yes(close & (age >= 8))
    c.update(speaker=yes(close & same), diff=yes(close & ~same), ranged=yes(close), burst=burst)

    def pack(i, d, k):
        a, b, e = np.unique(np.c_[i, d, k], axis=0).T
        return dict(i=a, age=b, sector=e, pose=c["p"][:, 5])

    def one(m):
        return pack(at[m], age[m], beta[m])

    def perturbed(m):
        return pack(at[m], age[m] // 8 * 8 + 4, fuzzy[m])

    cards = dict(
        link=one(close),
        prior=one(close & (age > 0)),
        occlusion=one(r <= 600 * factor),
        approx=perturbed((r <= rmax) & keep),
        stress=perturbed((r <= factor * rmax) & keep & active),
    )
    i, d = np.unique(np.c_[at[close], age[close]], axis=0).T
    block = d // 8

    def frombins(q):
        a, b = np.where(q)
        return pack(i[a], d[a], b)

    cards["gate"] = frombins(bins[i, block])
    past = (block + 1).clip(max=5)
    old = bins[i, past]
    cards["shift"] = frombins(np.where(old.any(1)[:, None], old, bins[i, block]))
    on = np.zeros((len(g), 48), bool)
    on[i, d] = True
    cards["sync"] = one(on[at, age])

    # Determine which rows actually differ, including multiple sectors
    # on one tick and simultaneous nonlocal reports.
    def count(name):
        return np.bincount(cards[name]["i"], minlength=len(g))

    c["ambiguous"] = count("gate") > count("link")
    c["collision"] = count("sync") > count("link")
    assert (count("gate") >= count("sync")).all() and (count("sync") >= count("link")).all()
    return x, cards, mask


def labels(t, c, x):
    future = effects(t, c, x)
    trade = future["trade"]
    result = {k: future[k] for k in ["hit", "trade", "late", "hold", "distinct", "net", "pay", "safe", "turn", "win"]}
    c["gap"] = c["victim_fell"]
    result.update(
        late_trade=trade & (c["killed"] >= 64),
        wait_trade=trade & (c["shot"] >= 64) & (c["shot"] <= c["killed"]),
        plan_trade=trade & (c["gap"] >= 16) & (c["shot"] >= c["gap"]) & (c["killed"] >= 64),
    )
    return result


def clocks(c, card):
    # Exact report timestamps and their recent history, without matching
    # the signal to a particular bearing. Preserve multiple pulses.
    key = np.unique(64 * card["i"] + card["age"])
    i = key // 64
    d = key % 64
    n = len(c["g"])
    bins = np.zeros((n, 6))
    np.add.at(bins, (i, d // 8), 1)
    count = bins.sum(1)
    yes = count > 0
    first = np.zeros(n)
    np.maximum.at(first, i, d)
    last = np.full(n, 48.0)
    np.minimum.at(last, i, d)
    recent = last < 8
    fresh = last == 0
    previous = first >= 8
    longer = last >= 8
    near = c["near"]
    active = np.c_[
        bins,
        yes,
        count,
        count > 1,
        last / 48,
        first / 48,
        yes * (first - last) / 48,
        near * yes,
        recent,
        fresh,
        previous,
        fresh & previous,
        longer & yes,
        near * recent,
        near * fresh,
        near * previous,
    ]
    return active, yes, recent, fresh


def context(c, active, belief):
    pose = c["p"][:, 5]
    old = c["p"][:, 3]
    before = c["p"][:, 2]
    motion = pose[:, :2] - old[:, :2]
    previous = old[:, :2] - before[:, :2]
    pace = norm(motion) / 30
    travel = angle(motion) - c["yaw"]
    advance = cosine(travel) * pace
    across = sine(travel) * pace
    spin = wrap(c["yaw"] - old[:, 3]).clip(-25, 25) / 25
    drift = wrap(old[:, 3] - before[:, 3]).clip(-25, 25) / 25
    before_yaw = wrap(c["yaw"] - before[:, 3]).clip(-45, 45) / 45
    clear = (pose[:, 14] <= 0) & (pose[:, 9] == 0) & (pose[:, 8] > 0)
    beta = c["rel"]
    b = belief
    ok = active[:, None]
    # Predictions already in the delayed gun buffer. These interactions
    # do not use a distinct close bearing.
    local = ok * b[:, [0, 1, 3, 4, 5, 9, 11, 13]]
    oldview = np.c_[
        sine(beta),
        cosine(beta),
        sine(beta) * spin,
        abs(spin),
        abs(drift),
        abs(before_yaw),
        advance,
        pace,
        norm(previous) / 30 - pace,
        across * sine(beta),
        c["front"],
        clear,
        pose[:, 5] / 100,
        pose[:, 10] > 0,
        c["near"] * clear,
    ]
    angular = np.c_[
        spin * b[:, 0],
        drift * b[:, 0],
        before_yaw * b[:, 0],
        across * b[:, 0],
        advance * b[:, 1],
        pace * b[:, 4],
        clear * b[:, 4],
        clear * b[:, 13],
        (b[:, 11] - b[:, 5]) * pace,
    ]
    return np.c_[local, ok * oldview, ok * angular]


def train(t, c, cards, mask, truth):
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
    model = partial_ridge(t, c, base, truth)
    sets = {k: {} for k in t["folds"]}

    def fit(name, *parts):
        x = np.column_stack(parts)
        assert np.isfinite(x).all()
        for split, (p, _) in model(x, None).items():
            sets[split][name] = p.clip(0.0001, 0.9999)

    fit("buffer", np.empty((len(g), 0)))
    act, _ = individual(t, c, cards["link"], mask, 0, 6, xy)
    fit("count", act)
    belief = {"buffer": baseline}
    for k, card in cards.items():
        _, flag, recent, fresh = clocks(c, card)
        extra = individual(t, c, card, mask, 0, 6, xy)[0]
        # Counts always derive from the exact same timestamps alone.
        if k in ("gate", "sync", "link", "shift"):
            np.testing.assert_allclose(act, extra)
        now = estimate(init + sector(t, c, card, xy, k))
        belief[k] = now
        fit(k, extra, 3 * (now - baseline))
        if k in ("link", "approx", "stress", "occlusion", "prior"):
            ring = estimate(init + sector(t, c, card, xy, "ring"))
            belief[k + "_ring"] = ring
            fit(k + "_ring", extra, 3 * (ring - baseline))
            shifted = estimate(init + sector(t, c, card, xy, "rotate"))
            fit(k + "_rotate", extra, 3 * (shifted - baseline))
    for k, truth_brier in [("buffer", 0.03742833), ("link", 0.036842)]:
        err = ((sets["strict"][k][:, 0] - truth[:, 0]) ** 2)[c["ok"]].mean()
        assert abs(err - truth_brier) < 1e-6, err
    np.testing.assert_allclose(belief["gate"][~c["ambiguous"]], belief["link"][~c["ambiguous"]], atol=1e-6)
    timer, flag, recent, fresh = clocks(c, cards["link"])
    ctx = context(c, flag, baseline)
    latest = context(c, recent, baseline)
    snap = context(c, fresh, baseline)
    presence = 3 * (belief["link_ring"] - baseline)
    fit("aim", flag, ctx)
    fit("focus", timer, ctx)
    fit("immediate", timer, snap)
    fit("latest", timer, latest)
    fit("presence", timer, presence)
    fit("context", timer, presence, ctx)
    for k, name in [("gate", "gated"), ("link", "linked"), ("shift", "stale")]:
        fit(name, timer, presence, ctx, 3 * (belief[k] - belief["link_ring"]))
    compact(t, c, cards, truth, sets, belief, timer)
    return sets, belief


def compact(t, c, cards, truth, sets, belief, timer):
    # Calibrated opportunity model. Fit all targets at once under the
    # same penalty. Center predictors separately on each training fold.
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    g = c["g"]
    demo = t["group"][g]
    x = c["p"][:, 5]
    old = c["p"][:, 3]
    ally = t["anchor"][g]
    prev = t["injured"][g, 1]
    near = c["near"]
    speed = norm(x[:, :2] - old[:, :2]) / 30
    pace = norm(prev[:, :2] - ally[:, :2]) / 60
    closing = (norm(ally[:, :2] - old[:, :2]) - norm(ally[:, :2] - x[:, :2])) / 30
    angle = c["rel"]
    base = np.c_[
        near,
        near**2,
        cosine(angle),
        speed,
        closing,
        pace,
        abs(c["yaw_pace"]).clip(max=4) / 4,
        t["clock"][g] / 100,
        ally[:, 5] / 100,
        x[:, 5] / 100,
        x[:, 7] / 4000,
        x[:, 9],
        x[:, 10],
        (x[:, 8] > 0),
        x[:, 14].clip(max=1),
        t["victim"][g, 6],
        t["now"][:, 2],
        c["front"],
        t["side"][g],
        t["size"][g] / 4,
        t["other"][g] / 5,
        np.exp(-abs(angle) / 24),
    ]

    def layout(b):
        return b[:, [1, 2, 3, 4, 5, 8, 9, 11, 12, 13]]

    only = np.c_[base, layout(belief["buffer"])]

    def flags(clk):
        return clk[:, [6, 8, 13, 14, 15, 16, 18, 19]]

    features = {"small": only}
    features["odds"] = np.c_[only, flags(timer), layout(belief["link"])]
    # Same source cues as the direct models, no stacking of forecasts.
    # Restrict compact fits to trade horizons and return hits.
    use = [0, 1, 10, 11]
    for name, features0 in features.items():
        for split, folds in t["folds"].items():
            P = np.full_like(truth, np.nan)
            for train, test in folds:
                m = train[demo] & c["ok"]
                e = test[demo]
                u = features0[m]
                center = u.mean(0)
                scale = np.maximum(u.std(0), 0.15)
                X = np.c_[np.ones(len(u)), (u - center) / scale]
                Y = truth[m][:, use]
                shape = (X.shape[1], len(use))
                start = np.zeros(shape)
                start[0] = logit(Y.mean(0).clip(0.0005, 0.9995))
                target = X.T @ Y

                def loss(flat, X=X, shape=shape, target=target):
                    b = flat.reshape(shape)
                    pred = X @ b
                    p = expit(pred)
                    nll = np.log1p(np.exp(pred)).sum() - np.sum(b * target) + 20 * np.sum(b[1:] ** 2)
                    grad = X.T @ p - target
                    grad[1:] += 40 * b[1:]
                    return nll, grad.ravel()

                out = minimize(loss, start.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=14, ftol=1e-8))
                b = out.x.reshape(shape)
                P[np.ix_(e, use)] = expit(b[0] + ((features0[e] - center) / scale) @ b[1:])
            assert np.isfinite(P[:, use]).all()
            sets[split][name] = P
        print("compact", name, flush=True)


def score(t, c, cards, y, tests, sets, belief, rows):
    ok = c["ok"]
    g = c["g"]
    f = c["f"]
    groups = dict(
        all=ok,
        close=ok & c["ranged"],
        ambiguous=ok & c["ambiguous"],
        distinct=ok & ~c["ambiguous"] & c["ranged"],
        same_tick=ok & c["collision"],
        only_timing=ok & c["ambiguous"] & ~c["collision"],
        still=ok & c["ranged"] & c["still"],
        moving=ok & c["ranged"] & ~c["position"],
        ready=ok & c["ranged"] & c["ready"],
        offaxis=ok & c["ranged"] & c["offaxis"],
        initial=ok & c["ranged"] & c["initial"],
        other=ok & c["ranged"] & ~c["speaker"],
        both=ok & c["speaker"] & c["diff"],
        burst=ok & c["burst"],
    )

    def report(split, test, a, b, q, p, ref, target):
        ids = np.flatnonzero(groups[q])
        if len(ids) < 20:
            return
        err = ((p[ids] - target[ids]) ** 2).sum(1)
        prev = ((ref[ids] - target[ids]) ** 2).sum(1)
        extra = {}
        if target.shape[1] == 1:

            def nll(r):
                x = r[ids].clip(1e-6, 1 - 1e-6)
                w = target[ids]
                return -(w * np.log(x) + (1 - w) * np.log1p(-x)).mean()

            extra = dict(
                expected=p[ids].mean(),
                rate=target[ids].mean(),
                events=int(target[ids].sum()),
                nll=nll(p),
                nll_gain=nll(ref) - nll(p),
            )
        rows.append(
            dict(
                test=test,
                model=a,
                ref=b,
                split=split,
                subset=q,
                n=len(ids),
                wounds=len(np.unique(g[ids])),
                err=err.mean(),
                prev=prev.mean(),
                gain=(prev - err).mean(),
                **extra,
                **stats(f.iloc[ids], prev - err),
            )
        )

    pairs = [
        ("link", k)
        for k in (
            "gate",
            "sync",
            "shift",
            "link_rotate",
            "link_ring",
            "count",
            "prior",
            "buffer",
            "presence",
            "focus",
            "aim",
            "stress",
            "occlusion",
        )
    ]
    pairs.extend(
        [
            ("sync", "gate"),
            ("gate", "shift"),
            ("gate", "link_ring"),
            ("gate", "buffer"),
            ("focus", "presence"),
            ("focus", "latest"),
            ("focus", "immediate"),
            ("context", "presence"),
            ("linked", "gated"),
            ("linked", "context"),
            ("linked", "link"),
            ("gated", "context"),
            ("gated", "stale"),
            ("stress", "approx"),
        ]
    )
    for k in ["stress", "approx", "prior", "occlusion"]:
        pairs.extend([(k, "buffer"), (k, k + "_ring"), (k, k + "_rotate")])
    pairs.extend([("odds", "small"), ("odds", "link"), ("small", "buffer")])
    for a, b in pairs:
        if a in belief and b in belief:
            for q in ["all", "ambiguous", "same_tick"] if a == "link" else ["all"]:
                report(
                    "fixed",
                    "origin",
                    a,
                    b,
                    q,
                    belief[a][:, :2],
                    belief[b][:, :2],
                    np.c_[sine(c["target"]), cosine(c["target"])],
                )
        for split, bank in sets.items():
            for j, key in enumerate(tests):
                if a in ("odds", "small") and j not in (0, 1, 10, 11):
                    continue
                if key not in ("hit", "trade", "late", "late_trade", "wait_trade", "plan_trade") and (a, b) not in {
                    ("link", "gate"),
                    ("link", "link_ring"),
                    ("link", "buffer"),
                    ("stress", "buffer"),
                    ("linked", "context"),
                    ("gate", "buffer"),
                }:
                    continue
                menu = ["all"]
                if (
                    split == "strict"
                    and key in ("hit", "trade", "wait_trade")
                    and (a, b)
                    in {
                        ("link", "gate"),
                        ("link", "sync"),
                        ("link", "link_ring"),
                        ("link", "buffer"),
                        ("sync", "gate"),
                        ("stress", "buffer"),
                        ("odds", "link"),
                    }
                ):
                    menu = groups
                for q in menu:
                    report(split, key, a, b, q, bank[a][:, [j]], bank[b][:, [j]], y[:, [j]])
    z = dict(r=t["r"][g], tick=t["tick"][g])
    bank = sets["strict"]
    for test, time, levels in [
        ("hit", "hit", [0.30]),
        ("trade", "killed", [0.10, 0.20]),
        ("late_trade", "killed", [0.06, 0.10]),
        ("wait_trade", "killed", [0.04, 0.08]),
        ("plan_trade", "killed", [0.04]),
        ("late", "hit", [0.08]),
    ]:
        j = tests.index(test)
        for key in ["buffer", "count", "link", "gate", "sync", "context", "linked", "stress", "odds"]:
            if key == "odds" and j not in (0, 1, 10, 11):
                continue
            p = bank[key][:, j]
            for threshold in levels:
                at = alerts(z, 0, ok & (p >= threshold), p)
                if len(at) < 10:
                    continue
                good = at[y[at, j] > 0]
                rows.append(
                    dict(
                        test="calls_" + test,
                        split="strict",
                        subset="all",
                        model=key,
                        n=len(at),
                        events=len(good),
                        rate=len(good) / len(at),
                        expected=p[at].mean(),
                        threshold=threshold,
                        lead=np.median(c[time][good]) / 64 if len(good) else np.nan,
                        second=(c[time][good] >= 64).sum(),
                        before=((c["shot"][good] >= 64) & (c["shot"][good] <= c[time][good])).sum(),
                        **stats(f.iloc[at], y[at, j]),
                    )
                )
    for test, arm, ref, threshold in [
        ("hit", "link", "gate", 0.12),
        ("trade", "link", "buffer", 0.10),
        ("wait_trade", "odds", "link", 0.04),
    ]:
        j = tests.index(test)
        p = bank[arm][:, j]
        v = bank[ref][:, j]
        eligible = alerts(z, 0, ok & (p >= threshold), p)
        for typ, m in [
            ("good", y[:, j].astype(bool)),
            ("late", c["y"]["trade"] & (c["shot"] >= 64)),
            ("miss", y[:, j] == 0),
        ]:
            sub = eligible[m[eligible] & c["ranged"][eligible]]
            if not len(sub):
                continue
            k = sub[np.argmax((p - v)[sub])]
            u = g[k]
            row = f.iloc[k]

            def ticks(name, k=k):
                card = cards[name]
                a = card["i"] == k
                return list(zip(card["age"][a].tolist(), card["sector"][a].tolist()))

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
                "link",
                ticks("link"),
                "gate",
                ticks("gate"),
                "angle",
                c["actual"][k].round().tolist(),
                "first-shot hit fall kill lost",
                *(int(c[b][k]) for b in ["shot", "hit", "victim_fell", "killed", "lost"]),
                flush=True,
            )


def main():
    t, c = load()
    x, cards, mask = prepare(t, c)
    names = labels(t, c, x)
    ok = c["ok"]
    print("labels", {k: int(v[ok].sum()) for k, v in names.items()}, flush=True)
    print(
        "groups", {k: int(c[k][ok].sum()) for k in ["ambiguous", "collision", "ranged", "speaker", "diff"]}, flush=True
    )
    y = np.column_stack(list(names.values())).astype(float)
    sets, belief = train(t, c, cards, mask, y)
    rows = []
    score(t, c, cards, y, list(names), sets, belief, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "vesuvianitecue.csv", index=False, float_format="%.9f")
    selected = (
        (table.split == "strict")
        & (table.subset == "all")
        & (table.test == "hit")
        & (table.model.isin(["link", "odds"]))
    )
    print(
        table.loc[selected, ["model", "ref", "err", "prev", "gain", "series_low", "series_high"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()

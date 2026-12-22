"""Zirconolite. How fresh must other players' gun bearings be?

Development only, same Tourmalinite injury clocks. Keep decisions at tick
zero, the first fresh preplant gun injury to the living teammate. Forecast
for all 26,280 quiet helpers, including those who receive no gun report,
have no later chance or die before acting. No conditioning on a later
response, end or survival. The helper's own reports and pose remain current.
Only sharing of others' gun bearings is delayed. Current team telemetry,
including screen flags and knowledge of the wound, remains available, an
optimistic spectator stress test. No claim of player audibility, actual
communication, reaction or effective coaching.

Primary fixed before scoring. On strict held demos, compare D16 to its
own Count16 refit on helper gun HP to the shooter within the next two
seconds or earlier round end. Delay 16 means a 250 ms communication
lag, so only -23..-16 gunfire can enter remote reports. Both see
the number of other helpers providing this packet and its interaction
with distance to the wounded ally. Count16 receives no current peer
counts. D16 adds agreement of the reported sectors with 160 hypothetical
gun locations around the victim. No actual opposing position or true
attack identity enters these estimates. Report-age tests refit each arm.
Positive scores reduce loss. Whole-series intervals freeze fits. Teams
and maps are overlapping refits. Both external reserves remain closed.

Delay is in ticks (64 per second). Pool and Count are the paired models
at each latency. Every other living helper reports anonymous 30-degree
gun sectors relative to their own pose at the delayed window end.
Keep shots within 2000 units, mask a bin with nearby friendly gunfire,
and exclude self emissions. Event positions interpolate only between
samples available before dispatch. The older -39..-32 bin can use a
coarser -64..-32 interpolation. Hypotheses are at the current wound,
not where the victim stood at dispatch. Source measures squared circular
vector error against the actual wound shooter, a diagnostic only. Static
sight and projected movement use the same assumptions as Tourmalinite.

Local drops all other reporters' gun cues. Rotate shifts their sectors
by a quadrant. Immediate uses zero latency. Direct also sees the wounded
teammate's raw delayed sector features. Bridge adds their intersection
with the estimated source hypotheses. Drop loses 50% of helper messages
independently per opportunity, Jitter leaves a message intact half the
time and otherwise rotates it by one sector either way. Noisy combines
both. Missing is the matched reporter-count control for Drop and Noisy.
Refit each corruption for seeds 170, 271 and 372, averaging losses and
reporting the seed range. The same randomized masks apply across delays.
Intervals resample series, without re-drawing corruption or training.

Exploratory after initial results. Memory reports the most recent nonempty
bin per helper from a 24-tick buffer (three 8-tick windows). Re-express
old bearings at dispatch yaw and approximate the reporting location by
the dispatch pose. History uses just the corresponding reporter counts.
Misplaced rotates stored sectors 90 degrees. Noisy_mem applies both
perturbations to the dispatched memory with Thin_mem as the count
control. Corrupted naming counts and covered rows average three seeds.
Frozen uses the model trained on instant sharing but receives the current
delay at evaluation, compared with the delay-specific refit. Burst is a
retrospective split by whether the actual shooter fired in -31..-1. Other
is its complement. Onset requires a local gun emission at tick zero, no
earlier local emission for 31 ticks and no sampled enemy screen in -32..0.
None of those diagnostic labels changes a forecast or the primary sample.

Trade requires a gun kill of the victim by the original shooter and then
a gun kill of the shooter by the named helper, who survives through +128
or round end. Safe is return damage and survival, Late requires the first
personal shot at least 32 ticks later and by the hit. Turn and Toward are
the Labradorite first signed yaw excursion and centering targets through
+32. Naming takes the highest score at every injury with multiple eligible
helpers. Calls use the first crossing per round at .30 for damage and
.10 for trade. Lead is median seconds to success, Half counts at least
32 ticks before the helper's shot by their hit, Second counts at least
64 ticks to the target event. Examples are retrospective illustrations.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, eye, norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import base, bearing, condition, cosine, load, sine, unsigned, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from tourmalinitecue16 import D, R, listener, pooled, routes

LAGS = (0, 1, 8, 16, 32)


def packets(t, c):
    # Use data only through the end of each delayed window. Interpolation
    # endpoints never exceed that cutoff. All living helpers and gun
    # locations are projected at event time rather than at the wound.
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    fire = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(fire[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    lag = fire[pos, 1] - t["tick"][u]
    src = fire[pos, 2]
    ok = (lag >= -39) & (lag <= 0)
    u, lag, src = u[ok], lag[ok], src[ok]
    right = off.searchsorted(lag)
    left = right - 1
    alpha = ((lag - off[left]) / (off[right] - off[left]))[:, None, None]
    pose = x[u, left, :, :3] * (1 - alpha) + x[u, right, :, :3] * alpha
    delta = pose[np.arange(len(u)), src, None] - pose
    inside = (norm(delta) <= 2000) & (src[:, None] != np.arange(10))
    other = (src // 5) != t["v"][u] // 5
    # Descriptive only. Does the injury occur in an ongoing burst?
    burst = np.bincount(u[(lag < 0) & (lag >= -31) & (src == t["k"][u])], minlength=len(l)) > 0
    g = c["g"]
    j = c["j"]
    reports = {}
    for d in LAGS:
        cut = off.searchsorted(-d)
        assert off[cut] == -d
        latest = np.zeros((len(g), 12), bool)
        for gap in [0, 8, 16] if d in (8, 16) else [0]:
            a, b = np.where(inside & ((lag <= -d - gap) & (lag >= -d - gap - 7))[:, None])
            assert (off[right[a]] <= -d).all()
            w = u[a]
            mask = np.zeros((len(l), 10), bool)
            mask[w[~other[a]], b[~other[a]]] = True
            keep = other[a] & ~mask[w, b]
            a, b, w = a[keep], b[keep], w[keep]
            beta = angle(delta[a, b]) - x[w, cut, b, 3]
            az = ((beta + 15) // 30).astype(int) % 12
            rr = np.zeros((len(l), 10, 12), bool)
            rr[w, b, az] = True

            if gap == 0:
                recent = rr[g, j]
                wounded = rr[np.arange(len(l)), t["v"]]
            empty = ~latest.any(1)
            latest[empty] = rr[g[empty], j[empty]]
        reports[d] = (recent, wounded, x[g, cut, j], x[np.arange(len(l)), cut, t["v"]], latest)
    np.testing.assert_array_equal(reports[0][0], c["audio"][:, 1, 0])
    for d in (8, 16):
        np.testing.assert_array_equal(reports[d][0].any(1), c["audio"][:, 1, d // 8].any(1))
    return reports, burst[g]


def support(z, t):
    g = t["g"]
    beta = z["angle"]
    reach = np.exp(-z["length"] / 800)
    facing = np.exp(-abs(beta) / 23)
    side = sine(beta)
    wall, forward = z["lanes"][:, :, 0], z["lanes"][:, :, 1]
    vectors = [
        side,
        cosine(beta),
        np.log1p(z["length"] / 200),
        reach,
        facing,
        wall,
        wall * side,
        reach * side,
        wall * reach,
        wall * facing,
        facing * reach,
        forward,
        forward * reach,
        forward * facing,
    ]

    def estimate(logs):
        prob = np.exp(logs - logs.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        return np.column_stack([np.einsum("ij,ij->i", prob, v) for v in vectors])

    return np.log(z["prior"])[g], estimate


def sources(t):
    a = t["anchor"]
    yaw = np.deg2rad(a[:, 3, None] + np.repeat(D, len(R)))
    v = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=2)
    return eye(a)[:, None] + v * np.tile(R, len(D))[None, :, None]


def compass(targets, pose):
    delta = targets - eye(pose)[:, None]
    return dict(angle=wrap(angle(delta) - pose[:, 3, None]), length=norm(delta))


def foundation(t, c, prior, solo):
    motion, screen, h = base(t, c)
    step, gun = c["audio"][:, 0], c["audio"][:, 1]
    n = gun[:, 0].any(1)
    hist = np.column_stack(
        [a for r in [step[:, 0], step[:, 1:].any(1), gun[:, 1:].any(1)] for a in (unsigned(r), bearing(r, h))]
    )
    # Unlike Tourmalinite, never hold the current number of other
    # reporters fixed when testing delay or omission.
    raw = np.c_[
        motion,
        screen,
        hist,
        unsigned(gun[:, 0]),
        n * h["near"],
        t["now"][:, 6],
        n * h["front"],
        prior,
        condition(gun[:, 0], h),
        2 * (solo - prior),
    ]
    return raw, h


def perturb(r, seed, drop, noise):
    rand = np.random.default_rng(seed)
    available = rand.random(len(r)) > 0.50
    side = rand.choice([-1, 0, 1], size=len(r), p=[0.25, 0.50, 0.25])
    p = r.copy()
    if drop:
        p[~available] = False
    if noise:
        p = p[np.arange(len(r))[:, None], (np.arange(12) - side[:, None]) % 12]
    return p


def matrix(t, c, p, output):
    z = routes(t, c)
    g = t["g"]
    prior, estimate = support(z, t)
    own = listener(z, p[0][0])
    init = prior + own
    solo = estimate(init)
    common, h = foundation(t, c, estimate(prior), solo)
    targets = sources(t)
    own_r = p[0][0].any(1)

    def count(rr):
        n = rr.any(1)
        return np.bincount(g, weights=n)[g] - n

    output["angles"] = dict(solo=solo[:, :2])
    output["n"] = {}
    output["own"] = own_r
    # Yield only the changing term, keeping the identical design block.
    output["base"] = common
    for d, (reports, v, pose, vpose, memory) in p.items():
        observed = compass(targets[g], pose) if d else z
        ref = compass(targets, vpose)

        def extract(r, observed=observed):
            return estimate(init + pooled(t, listener(observed, r)))

        def presence(r):
            n = count(r)
            return np.c_[n, n * h["near"]]

        incidence = presence(reports)
        output["n"][d] = incidence[:, 0]
        peer = init + pooled(t, listener(observed, reports))
        mix = estimate(peer)
        output["angles"][f"d{d}"] = mix[:, :2]
        block = 2 * (mix - solo)
        if d in [8, 16]:
            buffer = presence(memory)
            output["memory"][d] = buffer[:, 0]
            yield d, "history", buffer
            yield d, "memory", np.c_[buffer, 2 * (extract(memory) - solo)]
            yield d, "misplaced", np.c_[buffer, 2 * (extract(np.roll(memory, 3, axis=1)) - solo)]
            if d == 16:
                for seed in [170, 271, 372]:
                    noisy = perturb(memory, seed, True, True)
                    inc = presence(noisy)
                    output["thin_mem"][seed] = inc[:, 0] > 0
                    yield d, "thin_mem" + str(seed), inc
                    yield d, "noisy_mem" + str(seed), np.c_[inc, 2 * (extract(noisy) - solo)]
        yield d, "count", incidence
        yield d, "pool", np.c_[incidence, block]
        yield d, "rotate", np.c_[incidence, 2 * (extract(np.roll(reports, 3, axis=1)) - solo)]
        # Additional message from the wounded teammate. Its angular
        # side is also available to its own direct comparator.
        recipient = np.c_[incidence, block, unsigned(v[g]), bearing(v[g], h), v[g] * h["near"][:, None]]
        with_v = estimate(peer + listener(ref, v)[g])
        yield d, "direct", recipient
        yield d, "bridge", np.c_[recipient, 2 * (with_v - mix)]
        if d in (0, 8, 16):
            for seed in [170, 271, 372]:
                missing = perturb(reports, seed, True, False)
                eroded = perturb(reports, seed, True, True)
                drop = presence(missing)
                output["thin"][d, seed] = drop[:, 0] > 0
                yield d, "missing" + str(seed), drop
                yield d, "noisy" + str(seed), np.c_[drop, 2 * (extract(eroded) - solo)]
                yield d, "drop" + str(seed), np.c_[drop, 2 * (extract(missing) - solo)]
                yield (
                    d,
                    "jitter" + str(seed),
                    np.c_[incidence, 2 * (extract(perturb(reports, seed, False, True)) - solo)],
                )
    yield -1, "local", np.zeros((len(g), 0))


def partial_ridge(t, c, base, y):
    # A partial regression on a common block is algebraically equivalent
    # to ridge on the entire matrix, with a free intercept. Factor the
    # common block once per split to audit many matched perturbations.
    demo = t["group"][t["g"]]
    fit = np.flatnonzero(c["ok"])
    fit = fit[np.argsort(demo[fit], kind="stable")]
    rows = np.split(fit, np.searchsorted(demo[fit], np.arange(1, demo.max() + 1)))

    def gram(a, b):
        return np.stack([a[i].T @ b[i] for i in rows])

    aa, ay = gram(base, base), gram(base, y)
    inverse = {}
    penalty = np.eye(base.shape[1]) * 80
    penalty[0, 0] = 0
    for split, folds in t["folds"].items():
        parts = []
        for train, test in folds:
            inv = np.linalg.inv(aa[train].sum(0) + penalty)
            w = inv @ ay[train].sum(0)
            i = np.flatnonzero(test[demo])
            parts.append((train, i, inv, w, base[i] @ w))
        inverse[split] = parts

    frozen = {}

    def apply(block, key):
        u = block.astype(float, copy=False)
        uu, au, uy = gram(u, u), gram(base, u), gram(u, y)
        results = {}
        reg = 80 * np.eye(u.shape[1])
        for split, parts in inverse.items():
            pred = np.zeros_like(y)
            stale = np.zeros_like(y)
            prior = []
            for index, (train, i, inv, w, p) in enumerate(parts):
                cross = au[train].sum(0)
                coeff = inv @ cross
                status = uu[train].sum(0) + reg - cross.T @ coeff
                b = np.linalg.solve(status, uy[train].sum(0) - cross.T @ w)
                new = p - base[i] @ (coeff @ b)
                pred[i] = new + u[i] @ b
                if key == "fit":
                    prior.append((new, b))
                if key == "apply":
                    origin, before = frozen[split][index]
                    stale[i] = origin + u[i] @ before
            if key == "fit":
                frozen[split] = prior
            results[split] = (pred, stale)
        return results

    return apply


def forecasts(t, c, pack):
    y = c["y"]
    late = (c["shot"] >= 32) & (c["shot"] <= c["hit"])
    target = np.c_[
        y["hit"], y["trade"], y["clean"], y["hit"] & late, y["toward"], c["turn"] > 0, c["turn"] < 0, c["turn"] == 0
    ].astype(float)
    meta = {"memory": {}, "thin": {}, "thin_mem": {}}
    apply = None
    pred = {k: {} for k in t["folds"]}
    for d, key, tail in matrix(t, c, pack, meta):
        if apply is None:
            apply = partial_ridge(t, c, meta["base"], target)
        assert np.isfinite(tail).all()
        mode = ("fit" if d == 0 else "apply") if key == "pool" else None
        values = apply(tail, mode)
        for split, (v, frozen) in values.items():
            v = v.clip(0.0001, 0.9999)
            v[:, -3:] /= v[:, -3:].sum(1, keepdims=True)
            pred[split][d, key] = v
            if mode == "apply":
                old = frozen.clip(0.0001, 0.9999)
                old[:, -3:] /= old[:, -3:].sum(1, keepdims=True)
                pred[split][d, "frozen"] = old
        if key == "pool":
            print("lag", d, "peer coverage", (meta["n"][d][c["ok"]] > 0).sum(), flush=True)
    for table in pred.values():
        for d in [0, 8, 16]:
            for name in ["missing", "noisy", "drop", "jitter"] + (["thin_mem", "noisy_mem"] if d == 16 else []):
                table[d, name] = np.stack([table[d, name + str(i)] for i in [170, 271, 372]], axis=0)
    # Audit parity with the original instantaneous comparison.
    for name, expected in [("pool", 0.037359330), ("count", 0.037609476)]:
        score = ((pred["strict"][0, name][:, 0] - target[:, 0]) ** 2)[c["ok"]].mean()
        assert abs(score - expected) < 0.00000001, score
    del meta["base"]
    return target, pred, meta


def score(c, rows, meta, burst, y, pred):
    m = c["ok"]
    g = c["g"]
    source = np.c_[sine(c["target"]), cosine(c["target"])]

    def subset(d):
        on = meta["n"][d] > 0
        return {
            "all": m,
            "sent": m & on,
            "burst": m & burst,
            "other": m & ~burst,
            "onset": m & c["initial"] & c["clear"],
            "silent": m & ~on,
            "still": m & c["still"],
            "close": m & (c["near"] > np.exp(-600 / 650)),
        }

    def append(d, subset, q, split, test, k, ref, gain, err, prev, **detail):
        ids = np.flatnonzero(q)
        if len(ids) < 100:
            return
        rows.append(
            dict(
                test=test,
                split=split,
                delay=d,
                subset=subset,
                model=k,
                ref=ref,
                n=len(ids),
                wounds=len(np.unique(g[ids])),
                err=err[q].mean(),
                prev=prev[q].mean(),
                gain=gain[q].mean(),
                **detail,
                **stats(c["f"].iloc[ids], gain[q]),
            )
        )

    for d in LAGS:
        u = meta["angles"][f"d{d}"]
        err = ((source - u) ** 2).sum(1)
        prev = ((source - meta["angles"]["solo"]) ** 2).sum(1)
        for name, q in subset(d).items():
            append(
                d,
                name,
                q,
                "fixed",
                "source",
                "pool",
                "solo",
                prev - err,
                err,
                prev,
                peer=(meta["n"][d][q] > 0).sum(),
                own=meta["own"][q].sum(),
            )
    for split, bank in pred.items():
        for d in LAGS:
            pairs = [
                ("pool", "count"),
                ("pool", "local"),
                ("pool", "rotate"),
                ("bridge", "direct"),
                ("bridge", "local"),
            ]
            if d:
                pairs.extend([("pool", "immediate"), ("pool", "frozen")])
            if d in (8, 16):
                pairs.extend([("memory", "history"), ("memory", "pool"), ("memory", "misplaced")])
            if d == 16:
                pairs.extend([("noisy_mem", "thin_mem"), ("noisy_mem", "noisy")])
            if d in (0, 8, 16):
                pairs.extend([("noisy", "missing"), ("drop", "missing"), ("jitter", "count")])
            for test, a in {
                "hit": slice(0, 1),
                "trade": slice(1, 2),
                "safe": slice(2, 3),
                "late": slice(3, 4),
                "toward": slice(4, 5),
                "turn": slice(5, 8),
            }.items():

                def get(k, bank=bank, d=d, a=a):
                    val = bank[0, "pool"] if k == "immediate" else bank[-1 if k == "local" else d, k]
                    return val[..., a] if val.ndim == 3 else val[None, :, a]

                def loss(k, get=get, a=a):
                    return np.square(get(k) - y[:, a]).sum(2)

                for k, ref in pairs:
                    if test not in ("hit", "trade") and (
                        split != "strict" or (k, ref) not in {("pool", "count"), ("memory", "history")}
                    ):
                        continue
                    err, prev = loss(k), loss(ref)
                    delta = prev - err
                    for name, q in subset(d).items():
                        if name != "all" and (
                            split != "strict" or test not in ("hit", "trade") or (k, ref) != ("pool", "count")
                        ):
                            continue
                        if k == "memory" and name in ("sent", "silent"):
                            continue
                        info = dict(peer=(meta["memory" if k == "memory" else "n"][d][q] > 0).sum())
                        if k == "noisy_mem":
                            info["peer"] = np.mean([a[q].sum() for a in meta["thin_mem"].values()])
                        if k in ("noisy", "drop"):
                            info["peer"] = np.mean([meta["thin"][d, i][q].sum() for i in [170, 271, 372]])
                        if test != "turn":
                            info.update(events=y[q, a].sum(), expected=get(k)[:, q].mean())
                        if len(delta) > 1:
                            # Average independent runs' losses, never their forecasts.
                            info.update(seed_min=delta[:, q].mean(1).min(), seed_max=delta[:, q].mean(1).max())
                        append(d, name, q, split, test, k, ref, delta.mean(0), err.mean(0), prev.mean(0), **info)


def action(t, c, pred, rows):
    g = c["g"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    m = c["ok"]
    w = np.flatnonzero(np.add.reduceat(m.astype(int), t["begin"]) >= 2)
    for test, index, threshold in [("hit", 0, 0.3), ("trade", 1, 0.1)]:
        y = c["y"][test]
        lag = c["hit"] if index == 0 else c["killed"]
        for split, bank in pred.items():
            for d in LAGS:
                picks = {}
                for name in ["count", "pool", "bridge", "local"] + (["memory", "history"] if d in [8, 16] else []):
                    p = bank[d if name != "local" else -1, name][:, index]
                    best = np.maximum.reduceat(np.where(m, p, -1), t["begin"])
                    picks[name] = np.minimum.reduceat(
                        np.where(m & (p == best[g]), np.arange(len(g)), len(m)), t["begin"]
                    )[w]
                    if split != "strict" or (d != 0 and name == "local"):
                        continue
                    ix = alerts(z, 0, m & (p >= threshold), p)
                    good = ix[y[ix]]
                    rows.append(
                        dict(
                            test="calls_" + test,
                            model=name,
                            delay=d,
                            split=split,
                            subset="first",
                            n=len(ix),
                            events=len(good),
                            mean=y[ix].mean(),
                            expected=p[ix].mean(),
                            lead=np.median(lag[good]) / 64,
                            half=((c["shot"][good] >= 32) & (c["shot"][good] <= c["hit"][good])).sum(),
                            second=(lag[good] >= 64).sum(),
                            **stats(c["f"].iloc[ix], y[ix].astype(float)),
                        )
                    )
                for name, ref in [("pool", "count"), ("pool", "local"), ("bridge", "local")] + (
                    [("memory", "history"), ("memory", "pool")] if d in [8, 16] else []
                ):
                    i, j = picks[name], picks[ref]
                    np.testing.assert_array_equal(g[i], w)
                    a, b = y[i], y[j]
                    delta = a.astype(float) - b
                    rows.append(
                        dict(
                            test="name_" + test,
                            model=name,
                            ref=ref,
                            delay=d,
                            split=split,
                            subset="multi",
                            n=len(w),
                            events=a.sum(),
                            base_events=b.sum(),
                            changed=(i != j).sum(),
                            gained=(a & ~b).sum(),
                            lost=(~a & b).sum(),
                            gain=delta.mean(),
                            second=(a & (lag[i] >= 64)).sum(),
                            **stats(c["f"].iloc[i], delta),
                        )
                    )

                if split == "strict" and d in [0, 8, 16]:

                    def top(events, w=w, index=index):
                        p = events[:, index]
                        high = np.maximum.reduceat(np.where(m, p, -1), t["begin"])
                        return np.minimum.reduceat(np.where(m & (p == high[g]), np.arange(len(m)), len(m)), t["begin"])[
                            w
                        ]

                    for name, ref in [("noisy", "missing")] + ([("noisy_mem", "thin_mem")] if d == 16 else []):
                        i = np.stack([top(evt) for evt in bank[d, name]])
                        j = np.stack([top(evt) for evt in bank[d, ref]])
                        u, v = y[i].astype(float), y[j].astype(float)
                        delta = u - v
                        rows.append(
                            dict(
                                test="name_" + test,
                                model=name,
                                ref=ref,
                                delay=d,
                                split=split,
                                subset="multi",
                                n=len(w),
                                events=u.sum(1).mean(),
                                base_events=v.sum(1).mean(),
                                changed=(i != j).sum(1).mean(),
                                gained=(u > v).sum(1).mean(),
                                lost=(u < v).sum(1).mean(),
                                gain=delta.mean(),
                                second=((u == 1) & (lag[i] >= 64)).sum(1).mean(),
                                **stats(c["f"].iloc[i[0]], delta.mean(0)),
                            )
                        )


def examples(t, c, meta, bank):
    m, g = c["ok"], c["g"]
    w = np.flatnonzero(np.add.reduceat(m.astype(int), t["begin"]) >= 2)

    def pick(d, name):
        p = bank[d, name][:, 1]
        best = np.maximum.reduceat(np.where(m, p, -1), t["begin"])
        return np.minimum.reduceat(np.where(m & (p == best[g]), np.arange(len(g)), len(m)), t["begin"])[w]

    trade = c["y"]["trade"]
    for k, d, ref in [
        ("buffer", 16, "history"),
        ("late", 16, "count"),
        ("early", 8, "count"),
        ("instant", 0, "count"),
        ("gone", 0, "pool"),
    ]:
        main = "memory" if k == "buffer" else "pool"
        i, j = pick(d, main), pick(16 if ref == "pool" else d, ref)
        cases = trade[i] & ~trade[j]
        print(k, "improved trades", cases.sum(), flush=True)
        if not cases.any():
            continue
        u = np.flatnonzero(cases)
        lift = bank[d, main][i[u], 1] - bank[(16 if ref == "pool" else d), ref][i[u], 1]
        at = u[lift.argmax()]
        f = t["frame"].iloc[w[at]]
        print(
            "EX",
            k,
            f.series,
            f.demo,
            int(f["round"]),
            t["r"][w[at]],
            t["tick"][w[at]],
            slot(t["k"][w[at]]),
            slot(t["v"][w[at]]),
            flush=True,
        )
        for h in [i[at], j[at]]:
            print(
                slot(c["j"][h]),
                "lag0,1,8,16,32 peer counts",
                *[int(meta["n"][a][h]) for a in LAGS],
                "pool",
                *[round(bank[a, "pool"][h, 1], 4) for a in LAGS],
                "count",
                *[round(bank[a, "count"][h, 1], 4) for a in LAGS],
                "m16/history",
                round(bank[16, "memory"][h, 1], 4),
                round(bank[16, "history"][h, 1], 4),
                "turn shot hit vfall kill lost",
                *(int(c[n][h]) for n in ["lead", "shot", "hit", "victim_fell", "killed", "lost"]),
                flush=True,
            )


def main():
    t, c = load()
    assert c["ok"].sum() == 26280
    pack, burst = packets(t, c)
    target, pred, meta = forecasts(t, c, pack)
    rows = []
    score(c, rows, meta, burst, target, pred)
    action(t, c, pred, rows)
    examples(t, c, meta, pred["strict"])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zirconolitecue.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.test == "hit")
            & (out.subset == "all")
            & (out.split == "strict")
            & (out.ref.isin(["count", "missing", "direct"])),
            ["delay", "model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()

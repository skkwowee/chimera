"""Brookite. Which smoke screens conceal a delayed first strike?

One vote per distinct active smoke per regular preplant pause in development,
grouping all Teak pairs behind it. At least one direction must have a
plausible unflashed wall and viewport line now, with exactly one smoke
crossing either eye-to-torso segment. The roster of crossed pairs is
frozen for the forecast. Delayed means the first opposing gun HP damage
on ANY such pair is in ticks 64..320. Earlier screen hits count as misses,
as do short rounds without hits. Other fights can happen first. Clean means
a unique directed first edge, then its target dead (any cause, including
instant death) and shooter alive through tick 320 or round end. These
outcomes need not occur at the original location or while obscured.

Primary compares Brier of Soft versus Base on delayed hits with strict
held event, both teams and map. Train hazards of first damage in bins
1..63, 64..127, 128..191, 192..255 and 256..320. Base includes a fresh
smoke flag, current smoke and player geometry, pressure, gun readiness,
movement and firing. Soft adds Iroko's fixed opening ramp from age 20 to
21 seconds, averaged within bin. Hard uses 22.0625 seconds, Early moves
the ramp five seconds earlier, Wrong uses the closest alternative active
screen to one pair's midpoint (zero age if absent). Direct instead trains
the delayed outcome itself with the five ramp averages. Never use future
expiry, coordinates, deaths, realized hit bin or direction at inference.

Exploratory after inspection of Soft and Direct. Pulse tests a transient
opening instead of a permanently open line. Use a triangular response
centered at 20.5 seconds and zero at +/-1.5s. Test the identical shape
on another screen or centered five seconds early. Also refit the direct
classifier with no clock or other clocks and measure time resolution
at each bin, including early-hit forecasts in the scoring average.
This model search on the same development plays is not independent.

Branch pricing learns conditional direction and clean outcome on training
hits, using symmetric T/CT fits. The side model includes ties in the null
via a separate tie rate. Readiness adds aim and its interactions
with readiness, view and range to side posture and fire controls. Earlier
uses half-second old aim with the same geometry and readiness. Peer replaces aim with
another living ally's view toward the same target, falling back to self
if alone. All priors and fits use outer training only. The held forecast
sums over possible future bins and directions including no-hit mass.
The Direct branch rescales Soft's delayed mass to the Direct estimate
without altering its conditional bin or side forecasts. Side Brier sums
the T and CT squared errors. Positive gains lower
error. Each overlapping panel is refit. Whole-series bootstrap intervals
hold predictions fixed, excluding model selection and retraining.

Watch is an exploratory stronger delayed target requiring this screen
strictly before any other opposing gun HP and at least one second before
any participant's next shot. Prefix pressure controls include strongest
alternative alignments, potential vision and recent discharges. Refits
use direct classifiers. Project and Reverse add outside and within-screen
opportunities from Edgeboard's clipped motion probe, and Balsa's projected
clearance of the frozen smoke. Global-first is a race between fixed
partners and all other pairs. It does not require the shooter to remain
on a ray, and it permits unrelated discharges. Other labels do not impose
this race. Never use these labels to gate predictions.

Retrospective review uses Balsa's impact coordinates only for delayed
unique hits with one gun pair damaging on that tick, requiring the
attacking direction to cross originally. Same_before and Same_after
separate continued crossing of the fixed starting ellipsoid at impact
before and at/after a logged expiry. Unknown_end covers missing expiry
by round end. Shooter and Target count exits where moving just that
endpoint would suffice. These can overlap. None are model inputs.

For each threshold use highest qualifying probability on the first
eligible clock per round. Side calls take the higher side probability.
Quiet requires no gunfire by any linked player in the prior 128 ticks
including the pause. First takes one screen at the first qualifying
clock per round (youngest, then coordinates). Single and Multiple
refer to eligible pairs per screen. These subgroups are exploratory.
Shot lead refers to first subsequent discharge by any linked player.
Global refers to preceding all other gun damage. Spectator-only geometry,
not rendered visibility, actual perception, tactical intent or causality.
"""

import numpy as np
import pandas as pd
from balsacue16 import motion
from havengrid16 import I, J
from history16 import OUT
from irokocue16 import logistic
from islegrid16 import SPLITS
from scipy.special import expit
from teakcue16 import read, stats

START = np.array([1, 64, 128, 192, 256])
END = np.array([63, 127, 191, 255, 320])


def setup():
    v = read()
    first, ix, g = np.unique(np.c_[v["r"], v["age"], v["xyz"]], axis=0, return_index=True, return_inverse=True)
    n = len(first)
    count = np.bincount(g)

    def pool(arr):
        m = np.full((n, *arr.shape[1:]), -np.inf)
        np.maximum.at(m, g, arr)
        return m

    z = {name: v[name][ix] for name in ("k", "r", "age", "wrong_age", "xyz", "alt", "owner")}
    z.update(
        pose=v["pose"][ix],
        flags=v["flags"],
        frame=v["frame"].iloc[ix].reset_index(drop=True),
        count=count,
        quiet=~pool(v["fired"]).astype(bool),
    )
    i, j = v["i"], v["j"]
    a = np.arange(n)
    actor = np.zeros((n, 10), bool)
    actor[g, i] = actor[g, j] = True
    with np.load(OUT / "estuarygrid-local.npz") as f:
        k = z["k"]
        np.testing.assert_array_equal(f["row"][k], z["r"])
        for key in ("tick", "died", "killer", "live"):
            z[key] = f[key][k]
        z["round_id"] = f["r"][k]
    x = v["x"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        y = f["state"][k]
        aim = y[:, :, 2].reshape(n, 10, 5)
        inside = np.zeros((n, 50), bool)
        inside[g, i * 5 + j - 5] = inside[g, j * 5 + i] = True
        assert np.array_equal(inside.sum(1), count * 2)
        outside = f["valid"][k] & ~inside
        cue = f["cue"][k]

        def vmax(value, where):
            return np.max(value * where, axis=1)

        z["pressure"] = np.stack(
            [
                vmax(v, outside)
                for v in (
                    y[:, :, 0],
                    y[:, :, 0] * y[:, :, 2],
                    y[:, :, 9],
                    y[:, :, 9] * y[:, :, 2],
                    cue[:, :, 0] * y[:, :, 0],
                    cue[:, :, 6],
                    y[:, :, 9] * actor[:, I],
                    y[:, :, 9] * actor[:, J],
                )
            ],
            axis=1,
        )
        for name, probe in zip(("forward", "reverse"), motion(v, v["pose"]), strict=True):
            move = f[name][k]
            z[name] = np.c_[
                pool(probe),
                vmax(move[:, :, 0], inside),
                vmax(move[:, :, 0] * y[:, :, 2], inside),
                vmax(move[:, :, 0] * y[:, :, 2], outside),
                vmax(move[:, :, 0] * y[:, :, 0], outside),
            ]
        danger = y[:, :, 2] * y[:, :, 9] * y[:, :, 16]
        np.testing.assert_allclose(x[:, 2], aim[g, i, j - 5])
        np.testing.assert_allclose(x[:, 3], aim[g, j, i])
    near = x[:, 0]
    now = x[:, 2:4]
    old = x[:, 7:9]
    ready = x[:, 16:18]
    blind = x[:, 24:26]
    health = x[:, 18:20]
    speed = x[:, 22:24]
    gear = x[:, 20:22]
    fire = x[:, 26:28]
    prior = x[:, 30:32]
    clear = v["clear"]
    assert (clear.sum(1) >= 1).all()
    z["base"] = np.c_[
        count,
        pool(near),
        pool(now.max(1)),
        pool(now.min(1)),
        pool(old.max(1)),
        pool((now - old).max(1)),
        pool(ready.mean(1)),
        pool(blind.max(1)),
        pool(speed.mean(1)),
        pool(fire.max(1)),
        pool(prior.max(1)),
        pool(clear.sum(1)),
        pool(x[:, 42:44].min(1)),
        pool(x[:, 50:52].mean(1)),
        x[ix, 40],
        x[ix, 36],
        x[ix, 38:40].sum(1),
        danger.max(1),
        z["age"] < 1,
    ]
    base = np.stack(
        [
            pool(q)
            for q in (
                speed,
                ready,
                blind,
                health,
                gear,
                fire,
                x[:, 28:30],
                prior,
                x[:, 50:52] / 125,
                x[:, 46:48] / 1000,
                clear,
                np.c_[v["owner"], ~v["owner"]],
            )
        ],
        axis=-1,
    )
    base = np.concatenate(
        [
            base,
            actor.reshape(n, 2, 5).sum(2)[..., None],
            z["live"].reshape(n, 2, 5).sum(2)[..., None],
            danger.reshape(n, 2, 25).max(2)[..., None],
        ],
        axis=-1,
    )
    # Rotate one ally within the surviving roster. Keep current distances
    # and readiness of the original participant unchanged.
    peer = np.arange(10)[None, :].repeat(n, 0)
    for m in a:
        for side in (0, 5):
            slots = side + np.flatnonzero(z["live"][m, side : side + 5])
            peer[m, slots] = np.roll(slots, 1)
    shifted = np.c_[aim[g, peer[g, i], j - 5], aim[g, peer[g, j], i]]

    def add(b):
        return np.concatenate(
            [base, np.stack([pool(m) for m in (b, b * ready * clear, near[:, None] * b)], -1)], axis=2
        )

    z["views"] = dict(posture=base, earlier=add(old), peer=add(shifted), ready=add(now))
    # Union the per-pair reports, with a single vote per directed link.
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    t = np.full((n, 10, 10), 999, int)
    shoot = np.full((n, 10), 999, int)
    for m, (r, tick) in enumerate(zip(z["round_id"], z["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, clock, u, w, gun, kind, hp = log[lo:hi].T
        lag = clock - tick
        use = (u >= 0) & (gun == 1) & (lag > 0) & (lag <= 320)
        hit = use & (w >= 0) & (kind == 0) & (hp > 0) & (u // 5 != w // 5)
        shot = use & (kind == 2)
        np.minimum.at(t[m], (u[hit], w[hit]), lag[hit])
        np.minimum.at(shoot[m], u[shot], lag[shot])
    report = np.c_[t[g, i, j], t[g, j, i]]
    np.testing.assert_array_equal(report, np.where(v["times"] <= 320, v["times"], 999))
    included = np.zeros_like(t, bool)
    included[g, i, j] = included[g, j, i] = True
    covered = np.where(included, t, 999)
    lead = covered.min((1, 2))
    other = np.where(included, 999, t).min((1, 2))
    unique = (lead <= 320) & ((covered == lead[:, None, None]).sum((1, 2)) == 1)
    u, w = np.divmod(covered.reshape(n, 100).argmin(1), 10)
    died = z["died"]
    clean = unique & (died[a, w] <= 320) & (died[a, u] > 320)
    late = (lead >= 64) & (lead <= 320)
    side = unique[:, None] & (u[:, None] // 5 == np.arange(2))
    z.update(
        lead=lead,
        other=other,
        unique=unique,
        u=u,
        w=w,
        clean=clean,
        late=late,
        side=side,
        won=np.c_[z["frame"].win, 1 - z["frame"].win],
        shot=np.where(actor, shoot, 999).min(1),
        actor=actor,
        bin=END.searchsorted(lead),
    )
    print(
        "screens, rounds, multi, first, late, late clean, late tied",
        n,
        len(np.unique(z["round_id"])),
        (count > 1).sum(),
        (lead <= 320).sum(),
        late.sum(),
        (late & clean).sum(),
        (late & ~unique).sum(),
        flush=True,
    )
    z["watch"] = late & (lead < other) & (z["shot"] >= 64)
    z["first"] = np.zeros(n, bool)
    z["first"][choose(z, np.ones(n, bool), np.ones(n), 0)] = True
    return z


def masks(z):
    t = np.arange(1, 321)[None, :] / 64
    age = z["age"][:, None]

    def block(x):
        return np.array([x[:, lo - 1 : hi].mean(1) for lo, hi in zip(START, END, strict=True)]).T

    def pulse(a):
        return block(np.clip(1 - abs(a + t - 20.5) / 1.5, 0, 1))

    return dict(
        base=None,
        pulse=pulse(age),
        pulse_early=pulse(age + 5),
        pulse_wrong=pulse(z["wrong_age"][:, None]),
        soft=block(np.clip(age + t - 20, 0, 1)),
        wrong=block(np.clip(z["wrong_age"][:, None] + t - 20, 0, 1)),
        early=block(np.clip(age + t - 15, 0, 1)),
        hard=block((age + t) >= 22.0625),
    )


def fit(x, y, out, penalty=40):
    loc = x.mean(0)
    scale = x.std(0).clip(min=0.025)

    def norm(b):
        return np.c_[np.ones(len(b)), ((b - loc) / scale).clip(-5, 5)]

    return expit(norm(out) @ logistic(norm(x), y, penalty=penalty))


def data(z):
    n = len(z["r"])
    age = masks(z)
    step = np.arange(5)
    # Include decaying pair geometry and fire interactions for early hazard.
    x = z["base"]
    fade = x[:, None, [1, 2, 3, 9, -1]] * np.exp(-step[None, :, None])
    time = np.broadcast_to(np.eye(5)[None, :, 1:], (n, 5, 4))
    bank = np.concatenate([np.broadcast_to(x[:, None, :], (n, 5, x.shape[1])), fade, time], -1)
    inputs = {key: bank if a is None else np.concatenate([bank, a[..., None]], -1) for key, a in age.items()}
    direct = {
        "direct" if key == "soft" else "direct_" + key: x if v is None else np.c_[x, v]
        for key, v in age.items()
        if key in ("soft", "base", "wrong", "hard", "early")
    }
    watch = {key: np.c_[v, z["pressure"]] for key, v in direct.items()}
    watch.update(project=np.c_[watch["direct"], z["forward"]], reverse=np.c_[watch["direct"], z["reverse"]])
    return inputs, direct, watch


def branches(z, train, test, x):
    # Direction conditional on a unique hit. Mirror each example, train
    # both directions jointly. Account for a small tie probability.
    observed = train & z["unique"]
    views = x[observed]
    prior = x[test]
    chosen = z["side"][observed]
    diff = views - views[:, ::-1]
    latency = z["bin"][observed]
    erode = np.exp(-latency / 1.5)
    ability = np.concatenate([diff, diff * erode[:, None, None]], axis=2)
    contrast = prior - prior[:, ::-1]
    stage = np.arange(5)
    forecast = np.broadcast_to(contrast[:, None], (len(prior), 5, 2, contrast.shape[-1]))
    powers = np.exp(-stage[None, :, None, None] / 1.5)
    predict = np.concatenate([forecast, forecast * powers], -1)

    def flat(v):
        return v.reshape(-1, v.shape[-1])

    p = fit(flat(ability), chosen.ravel(), flat(predict), penalty=160).reshape(-1, 5, 2)
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-5)
    q = observed.sum() / np.count_nonzero(train & (z["lead"] <= 320))
    # Conversion including instant death. Conditional on direction and
    # hit bin. The training shooter is known only in this conditional fit.
    row = np.arange(len(views))
    shooter = chosen.argmax(1)
    v = np.c_[views[row, shooter], views[row, 1 - shooter], latency, latency == 4]
    rolls = np.broadcast_to(prior[:, None], forecast.shape)
    u = np.broadcast_to(stage[None, :, None, None], (*forecast.shape[:3], 1))
    y = np.concatenate([rolls, rolls[:, :, ::-1], u, u == 4], axis=-1)
    conversion = fit(v, z["clean"][observed], flat(y), penalty=140).reshape(-1, 5, 2)
    return p * q, conversion


def panel(z, s):
    tr, te = z["flags"][s]
    k = z["k"]
    frame = z["frame"]
    test = te[:, k].any(0)
    assert (te[:, k].sum(0) <= 1).all()
    n = len(k)
    inputs, direct, watch = data(z)
    later = z["late"]
    hold = z["bin"][:, None] >= np.arange(5)
    point = z["bin"][:, None] == np.arange(5)
    hazard = {key: np.full((n, 5), np.nan) for key in inputs}
    sides = {key: np.full((n, 5, 2), np.nan) for key in z["views"]}
    convert = {key: np.full((n, 5, 2), np.nan) for key in z["views"]}
    overall = {key: np.full(n, np.nan) for key in direct}
    tail = {key: np.full(n, np.nan) for key in watch}
    for a, b in zip(tr, te, strict=True):
        train, check = a[k], b[k]
        if not check.any():
            continue
        assert not np.intersect1d(frame.series[train], frame.series[check]).size
        if s == "strict":
            for key in ("map", "event"):
                assert not np.intersect1d(frame[key][train], frame[key][check]).size

            def teams(m):
                return set("|".join(frame.pair[m].unique()).split("|"))

            assert not teams(train) & teams(check)
        use = train[:, None] & hold
        for key, x in inputs.items():
            h = fit(x[use], point[use], x[check].reshape(-1, x.shape[-1]), penalty=45).reshape(-1, 5)
            hazard[key][check] = h * np.cumprod(np.c_[np.ones(len(h)), 1 - h[:, :4]], axis=1)
        for key, x in direct.items():
            overall[key][check] = fit(x[train], later[train], x[check], penalty=45)
        for key, x in watch.items():
            tail[key][check] = fit(x[train], z["watch"][train], x[check], penalty=45)
        for key, view in z["views"].items():
            sides[key][check], convert[key][check] = branches(z, train, check, view)
    for val in hazard.values():
        np.testing.assert_array_equal(np.isfinite(val).all(1), test)
        assert (val[test].sum(1) <= 1.000001).all()
    timing = {key: x[:, 1:].sum(1) for key, x in hazard.items()}
    timing.update(overall)

    def integrate(key, signal):
        return (hazard[key][:, 1:, None] * signal[:, 1:]).sum(1)

    strike = {key: integrate("soft", v) for key, v in sides.items()}
    clean = {key: integrate("soft", v * convert[key]) for key, v in sides.items()}
    for key in ("base", "hard", "early", "wrong", "pulse"):
        strike[key] = integrate(key, sides["ready"])
        clean[key] = integrate(key, sides["ready"] * convert["ready"])
    for bank in (strike, clean):
        bank["direct"] = bank["ready"] * timing["direct"][:, None] / timing["soft"][:, None]
    strike["coin"] = np.stack((timing["soft"],) * 2, axis=1) / 2
    clean["coin"] = np.stack((clean["ready"].mean(1),) * 2, axis=1)
    return test, timing, strike, clean, hazard, tail


def loss(z, test, split, rows, task, bank, y, choice, refs, scale=1):
    def score(p):
        e = (p - y) ** 2
        return e.sum(1) / scale if e.ndim == 2 else e

    def calibrate(p):
        y0 = y[m].reshape(-1)
        p = p[m].reshape(-1)
        return abs(np.bincount((10 * p).astype(int).clip(0, 9), p - y0)).sum() / m.sum() / scale

    for ref in refs:
        a = bank[ref]
        scopes = dict(all=test)
        if split == "strict" and ref in ("base", "posture", "wrong", "direct_base"):
            scopes.update(
                quiet=test & z["quiet"],
                multiple=test & (z["count"] > 1),
                next_open=test & (z["age"] >= 15) & (z["age"] < 20),
                alt=test & z["alt"],
            )
        if task == "delayed" and ref in ("direct_base", "direct_wrong") and choice == "direct":
            scopes.update(single=test & (z["count"] == 1), multiple=test & (z["count"] > 1), first=test & z["first"])
        b = bank[choice]
        for scope, m in scopes.items():
            f = z["frame"].iloc[m]
            base = score(a)[m]
            now = score(b)[m]
            gain = base - now
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    ref=ref,
                    model=choice,
                    n=m.sum(),
                    rounds=np.unique(z["round_id"][m]).size,
                    hits=y[m].sum(),
                    rate=y[m].sum() / m.sum() / scale,
                    forecast=b[m].sum() / m.sum() / scale,
                    ece=calibrate(b),
                    prior_ece=calibrate(a),
                    base=base.mean(),
                    score=now.mean(),
                    gain=gain.mean(),
                    **stats(f, gain),
                )
            )


def choose(z, test, p, th):
    ok = np.flatnonzero(test & (p >= th))
    rank = np.lexsort((ok, -p[ok], z["tick"][ok], z["round_id"][ok]))
    eligible = ok[rank]
    return eligible[np.unique(z["round_id"][eligible], return_index=True)[1]]


def alerts(z, test, s, rows, task, bank, y, keys, levels):
    for name in keys:
        score = bank[name]
        metric = score.max(1) if score.ndim > 1 else score
        for threshold in levels:
            for scope, mask in (("all", test), ("quiet", test & z["quiet"])):
                use = choose(z, mask, metric, threshold)
                if not len(use):
                    continue
                selected = score[use]
                lead = z["lead"][use]
                late = z["late"][use]
                side = selected.argmax(1) if score.ndim > 1 else None
                good = y[use, side] if side is not None else y[use]
                CI = stats(z["frame"].iloc[use], good.astype(float))
                rows.append(
                    dict(
                        split=s,
                        task=task + "_call",
                        scope=scope,
                        model=name,
                        threshold=threshold,
                        n=len(use),
                        hits=good.sum(),
                        rate=good.mean(),
                        forecast=metric[use].mean(),
                        rate_low=CI.get("series_low"),
                        rate_high=CI.get("series_high"),
                        earlier=(lead < 64).sum(),
                        no_hit=(lead > 320).sum(),
                        delayed=late.sum(),
                        clean=(good & z["clean"][use]).sum(),
                        global_first=(good & (lead < z["other"][use])).sum(),
                        before_shot=(good & (z["shot"][use] >= 64)).sum(),
                        both_leads=(good & (lead < z["other"][use]) & (z["shot"][use] >= 64)).sum(),
                        median_seconds=np.median(lead[good]) / 64 if good.any() else np.nan,
                        won=(z["won"][use, side] * good).sum() if side is not None else np.nan,
                    )
                )


def audit(z, test, timing, rows):
    """Separate movement from a stationary line at the first hit, for review only."""
    from balsacue16 import PATH, crossing

    n = len(test)
    f = z["frame"]
    eligible = z["late"] & z["unique"] & test
    actors = np.c_[z["u"], z["w"]]
    start = z["pose"][np.arange(n)[:, None], actors][:, :, [0, 1, 2, 11]]
    impact = np.full_like(start, np.nan, dtype=float)
    expiry = np.full(n, 99999, int)
    with np.load(PATH) as tape:
        for (series, demo), group in f.groupby(["series", "demo"]).indices.items():
            name = f"{series}_{demo}"
            records = tape[name]
            with np.load(OUT / "smokecenters_local" / (name + ".npz")) as smoke:
                issue, expire, rounds = smoke["start"], smoke["end"], smoke["rounds"]
            for m in group[eligible[group]]:
                now = z["tick"][m]
                pop = now - int(64 * z["age"][m])
                end = rounds[f["round"].iloc[m] - 1, 1]
                take = (issue[:, 0] == pop) & (abs(issue[:, 2:] - z["xyz"][m]).max(1) < 0.01)
                assert take.sum() == 1
                tag = issue[take, 1][0]
                stop = expire[(expire[:, 1] == tag) & (expire[:, 0] >= pop) & (expire[:, 0] <= end), 0]
                if len(stop):
                    expiry[m] = stop.min() - now
                    assert expiry[m] > 0
                events = records[(records[:, 0] == now + z["lead"][m]) & (records[:, 1] == 0)]
                assert len(events)
                if len(np.unique(events[:, 2])) == 1:
                    impact[m] = events[0, 6:].reshape(2, 4)
    ok = eligible & np.isfinite(impact).all((1, 2))
    in_line = crossing(start[:, 0], start[:, 1], z["xyz"]) <= 1
    holds = crossing(impact[:, 0], impact[:, 1], z["xyz"]) <= 1
    attacker = crossing(impact[:, 0], start[:, 1], z["xyz"]) > 1
    target = crossing(start[:, 0], impact[:, 1], z["xyz"]) > 1
    expired = expiry <= z["lead"]
    active = (expiry < 99999) & ~expired
    original = ok & in_line
    print("review", eligible.sum(), ok.sum(), original.sum())
    pred = np.zeros(n, bool)
    pred[choose(z, test, timing["direct"], 0.5)] = True
    age = z["age"]
    for key, mask in dict(
        all=test, young=age < 15, ramp=(age >= 15) & (age < 20), old=age >= 20, watch=z["watch"], direct50=pred
    ).items():
        m = mask & original
        if m.any():
            rows.append(
                dict(
                    task="review",
                    scope=key,
                    split="strict",
                    n=m.sum(),
                    delayed=(mask & eligible).sum(),
                    hits=(m & holds).sum(),
                    rate=holds[m].mean(),
                    clean=(m & z["clean"]).sum(),
                    expires=(m & expired).sum(),
                    same_after=(m & holds & expired).sum(),
                    same_before=(m & holds & active).sum(),
                    unknown_end=(m & (expiry == 99999)).sum(),
                    exit_line=(m & ~holds).sum(),
                    shooter=(m & ~holds & attacker).sum(),
                    target=(m & ~holds & target).sum(),
                    clean_same=(m & holds & z["clean"]).sum(),
                    clean_exit=(m & ~holds & z["clean"]).sum(),
                    **stats(f.iloc[m], holds[m].astype(float)),
                )
            )
    return original, holds, expiry


def examples(z, timing, strike, clean, test, watch, rows):
    from peonycue16 import slot

    original, holds, expiry = audit(z, test, timing, rows)
    chosen = choose(z, test & z["quiet"], watch["direct"], 0.2)
    pick = chosen[np.argsort(-watch["direct"][chosen])]
    for m in pick[:15]:
        f = z["frame"].iloc[m]
        u = z["u"][m]
        w = z["w"][m]
        print(
            "call",
            m,
            f["pair"],
            f["map"],
            f["round"],
            f["seconds"],
            "tape",
            z["round_id"][m],
            z["tick"][m],
            "age",
            round(z["age"][m], 3),
            "screen",
            "/".join(slot(k) for k in np.flatnonzero(z["actor"][m])),
            "watch",
            np.round([watch[k][m] for k in ("direct", "direct_base")], 3),
            "p",
            np.round([timing[k][m] for k in ("direct", "direct_base", "soft", "pulse")], 3),
            "strike",
            np.round(strike["direct"][m], 3),
            "clean",
            np.round(clean["direct"][m], 3),
            "lead",
            z["lead"][m],
            "edge",
            slot(u) + ">" + slot(w) if z["unique"][m] else "-",
            "shot",
            z["shot"][m],
            "other",
            z["other"][m],
            "died",
            z["died"][m, [u, w]] if z["unique"][m] else "-",
            "win",
            f["win"],
            "review",
            int(holds[m]) if original[m] else -1,
            expiry[m],
        )


def calibration(z, test, rows, timing, hazard):
    for low, high in [(0, 1), (1, 15), (15, 16), (16, 18), (18, 20), (20, 23)]:
        m = test & (z["age"] >= low) & (z["age"] < high)
        for key in ("base", "soft", "direct", "pulse"):
            late = z["late"][m]
            rows.append(
                dict(
                    task="age",
                    split="strict",
                    scope=f"{low}to{high}",
                    model=key,
                    n=m.sum(),
                    hits=late.sum(),
                    rate=late.mean(),
                    forecast=timing[key][m].mean(),
                    earlier=(z["lead"][m] < 64).sum(),
                    delayed=late.sum(),
                    clean=(late & z["clean"][m]).sum(),
                    early_forecast=hazard[key][m, 0].mean() if key in hazard else np.nan,
                )
            )
    for key in ("base", "soft", "direct", "pulse"):
        for u in range(6):
            m = test & (np.minimum(np.floor(timing[key] * 10), 5) == u)
            if m.any():
                rows.append(
                    dict(
                        task="bin",
                        scope=str(u),
                        split="strict",
                        model=key,
                        n=m.sum(),
                        hits=z["late"][m].sum(),
                        rate=z["late"][m].mean(),
                        forecast=timing[key][m].mean(),
                    )
                )


def main():
    z = setup()
    rows = []
    late = z["late"]
    first = late[:, None] & z["side"]
    safe = first & z["clean"][:, None]
    for s in SPLITS:
        test, timing, strike, clean, hazard, watch = panel(z, s)
        loss(z, test, s, rows, "delayed", timing, late, "soft", ("base", "wrong", "early", "hard"))
        loss(
            z, test, s, rows, "delayed", timing, late, "pulse", ("base", "soft", "pulse_early", "pulse_wrong", "direct")
        )
        loss(
            z,
            test,
            s,
            rows,
            "delayed",
            timing,
            late,
            "direct",
            ("base", "soft", "direct_base", "direct_wrong", "direct_early", "direct_hard"),
        )
        for target, bank, y in (("strike", strike, first), ("clean", clean, safe)):
            loss(z, test, s, rows, target, bank, y, "ready", ("base", "hard", "coin", "posture", "peer", "earlier"))
            loss(z, test, s, rows, target, bank, y, "direct", ("base", "ready", "pulse"))
        loss(
            z,
            test,
            s,
            rows,
            "watch",
            watch,
            z["watch"],
            "direct",
            ("direct_base", "direct_wrong", "direct_early", "direct_hard"),
        )
        loss(z, test, s, rows, "watch", watch, z["watch"], "project", ("direct", "reverse"))
        alerts(z, test, s, rows, "watch", watch, z["watch"], ("direct_base", "direct", "project"), (0.2, 0.3))
        # Cumulative incidence on this screen through each of five endpoints.
        curves = {k: p.cumsum(1) for k, p in hazard.items()}
        observed = z["lead"][:, None] <= END
        loss(z, test, s, rows, "curve", curves, observed, "soft", ("base", "hard", "wrong"), 5)
        loss(z, test, s, rows, "curve", curves, observed, "pulse", ("base", "soft", "pulse_early", "pulse_wrong"), 5)
        if s == "strict":
            calibration(z, test, rows, timing, hazard)
            examples(z, timing, strike, clean, test, watch, rows)
        alerts(
            z, test, s, rows, "delayed", timing, late, ("base", "soft", "pulse", "direct", "direct_base"), (0.4, 0.5)
        )
        alerts(z, test, s, rows, "strike", strike, first, ("ready", "direct"), (0.3,))
        alerts(z, test, s, rows, "clean", clean, safe, ("ready", "direct"), (0.2,))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "brookitecue.csv", index=False, float_format="%.10f")
    show = (tab.scope == "all") & (tab.split == "strict") & tab.gain.notna()
    print(
        tab[show][["task", "ref", "model", "n", "hits", "base", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )
    show = (tab.scope == "all") & (tab.split == "strict") & tab.threshold.notna()
    print(
        tab[show][["task", "model", "threshold", "n", "hits", "forecast", "rate", "both_leads"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Arfvedsonite. Who ends a support engagement in the first quarter second?

Spectator analysis on development only. Retain Riebeckite's 1,172
first trios. K scores a firearm kill, teammate H wounds R. Start
at the end of that hit tick. All three remain alive. Observe through
the first death of H, R or K, including that tick, for at most 16 ticks.
Stop at K's original kill +128 ticks or round end if earlier. Keep
short rounds. Time bins and ten outcome classes follow Crocidolite.
Score new roles only on the 1,161 untied impacts. The other 11 keep
their Riebeckite forecasts in the primary comparison.

Helper, Killer and Ally mean H, K and any other living teammate
respectively, against R. Counter and Outsider mean R or any other
opponent against H. Loss means any opponent against K. For each role,
a shot means any firearm discharge by that group. A hit or kill
requires firearm damage or death of the specified player. The same
person need not cause every event within a group. A gun report gives
no target. Reports can overlap, e.g. R's shot counts for Counter and
Loss, while the damage identifies H or K. Geometry, gun and step
reports are estimates. No claims of perception, intent or causal effect.

Use a wider source of nonlethal opposing injuries with one hurt report
to R and a living teammate of H (23,130 samples). Nominate the living
teammate with latest gun kill within 128 ticks for K, else the teammate
nearest R. Score the original K from the trio. Source features are two
pre-impact poses, shots, step reports, injury and roster through the hit
tick. For each available role fit ridge logistic heads for shot, hit
given shot, kill given hit, and early (+1..8) given kill. Ten source
observations have hits preceding a matching discharge. Keep these
for damage labels and exclude missing discharges from the conditional
hit fit. No such issue in scored trios. Use linear exposure discounts
for a shorter scheduled deadline, separately within each kill bin.

Gated multiplies the forecasts and fits intercept corrections by
role on first trios in each training block using the in-sample
predictions, prior precision six. Raw omits those corrections. Direct
uses an unconditional kill head. Earlier substitutes standardized
prior focus and sets current alignment interactions to training means.
No_shots sets firing and step terms to training means but retains
damage. These stress tests share the same fitted heads. Role panels
show marginal estimates before competition, with hit and shot
probabilities raised if necessary to cover predicted kills.

Normalize early kill masses if they sum above one. H and K kills
convert, a different ally's kill goes to Other. Early deaths of H
or K count as interruptions. Preserve Riebeckite Pair proportions
among later outcomes and Other for remaining mass. Counter replaces
only early interruption, Keep_H or Keep_risk retains that part of
Pair before normalization. Origin is Crocidolite. Price uses the
same training-only conditional win model as Pair, integrated over
the new forecasts. Simple uses resources alone.

Strict omits teams, event and map. Teams allows map. Maps omits map
only. First takes the first eligible trio each round. Fresh takes
no H gun report for 32 ticks before the hit. Positive loss differences
favor second. Intervals use 10,000 series resamples with predictions
fixed. Overlapping exploratory analyses. First crossing per round,
highest probability for ties. Lead in seconds on correct calls.
Examples selected after scoring.
"""

import numpy as np
import pandas as pd
from riebeckitecue16 import (
    OUT,
    assemble,
    clocks,
    combine,
    design,
    events,
    expit,
    features,
    labels,
    logistic,
    metrics,
    pool,
    records,
    scopes,
    signals,
    slot,
    summarize,
    transfer,
    unpack,
    window,
)

ROLES = ("helper", "killer", "ally", "counter", "outsider", "loss")


def position(x, stride):
    a = x[:, stride]
    yaw, pitch = np.deg2rad(a[:, :, 3:5]).transpose(2, 0, 1)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=-1)
    return a[:, :, :3], forward


def timing(e, r, t, h, p, k, deadline):
    i, ev = window(e, r, t, np.minimum(deadline, 16))
    _, tick, src, dst, g, b, amount = ev.T
    dt = tick - t[i]

    def first(mask):
        x = np.full(len(r), 999)
        np.minimum.at(x, i[mask], dt[mask])
        return x

    dead = (b == 1) & ((dst == h[i]) | (dst == p[i]) | (dst == k[i]))
    stop = first(dead)
    valid = (dt <= stop[i]) & (src >= 0) & (g == 1)
    ally = src // 5 == h[i] // 5
    names = (src == h[i], src == k[i], ally & (src != h[i]) & (src != k[i]), src == p[i], ~ally & (src != p[i]), ~ally)
    stamps = []
    for mask, victim in zip(names, (p, p, p, h, h, k), strict=True):
        who = mask & valid
        a = first(who & (b == 2))
        u = who & (dst == victim[i])
        y = first(u & (b == 0) & (amount > 0))
        z = first(u & (b == 1))
        assert (y <= z).all()
        stamps.append(np.c_[a, y, z])
    return np.stack(stamps, axis=1)


def observations(d, e, z, pair):
    r, t, h, p, x, sev = pool(d, e)
    n = len(r)
    # Detect subjects with a live third player at the exact reading.
    i, ev = window(e, r, t - 128, 128)
    _, tick, src, dst, g, b, dmg = ev.T
    age = t[i] - tick
    shot = (src >= 0) & (b == 2) & (g == 1)
    hp = x[:, 0, :, 5].copy()
    hit = (dst >= 0) & (b == 0) & (dmg > 0)
    now = hit & (age == 0)
    np.add.at(hp, (i[now], dst[now]), -dmg[now])
    killed = (dst >= 0) & (b == 1) & (age == 0)
    hp[i[killed], dst[killed]] = 0
    hp[np.arange(n), p] = sev[:, 0]

    def age_of(mask):
        a = np.full((n, 10), 999)
        np.minimum.at(a, (i[mask], src[mask]), age[mask])
        return a

    fired = age_of(shot)
    before = age_of(shot & (age > fired[i, src]))
    step = age_of((b == 3) & (src >= 0))
    gun = (g == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    past = age_of(gun & (b == 1) & (age > 0))
    # Representatives K are chosen without reading any later actions.
    idx = np.arange(10)
    own = idx // 5 == h[:, None] // 5
    eligible = own & (hp > 0) & (idx != h[:, None])
    dist = np.linalg.norm(x[:, 0, :, :3] - x[np.arange(n), 0, p, None, :3], axis=2)
    order = np.where(past < 999, past, 128 + dist)
    k = np.where(eligible, order, np.inf).argmin(1)
    good = eligible.any(1)
    # Append held features for each exact original K. A sampled injury can
    # have more than one qualifying prior kill. Never train on these copies.
    ids = np.r_[np.arange(n), z["index"]]
    h, p, t, r, x, sev, hp, past, fired, before, step = (
        v[ids] for v in (h, p, t, r, x, sev, hp, past, fired, before, step)
    )
    k = np.r_[k, z["k"]]
    valid = z["paired"]
    u = np.arange(len(r))
    live = hp > 0
    print(
        "source",
        good.sum(),
        "recent",
        np.sum(good & (past[:n][np.arange(n), k[:n]] < 999)),
        "held dead",
        (valid & ~live[n:][np.arange(len(valid)), z["k"]]).sum(),
        flush=True,
    )
    duration = np.r_[np.full(n, 16), z["deadline"]]
    truth = timing(e, r, t, h, p, k, duration)
    present = (idx // 5 == h[:, None] // 5) & live
    opposing = (idx // 5 != h[:, None] // 5) & live
    firing = (
        idx == h[:, None],
        idx == k[:, None],
        present & (idx != h[:, None]) & (idx != k[:, None]),
        idx == p[:, None],
        opposing & (idx != p[:, None]),
        opposing,
    )
    at = (p, p, p, h, h, k)
    xy, direction = position(x, 0)
    old, previous = position(x, 1)
    speed = np.linalg.norm(xy - old, axis=2).clip(0, 80) / 64
    activity = np.exp(-fired / 12)
    burst = (fired <= 8) & (before - fired <= 8)

    def pose(a, b, who):
        gap = a[u, who, None, :] - a
        gap[:, :, 2] -= 16
        dist = np.linalg.norm(gap, axis=2).clip(1)
        angle = np.rad2deg(np.arccos(((gap * b).sum(2) / dist).clip(-1, 1)))
        return angle, dist

    rr = pair["full"][ids][:, [6, 8, 9, 10, 11, 12, 14, 15, 16, 21, 22, 23, 25, 26, 27, 30]]

    # Relative geometry from each candidate shooter to the named target.
    def block(j, shooters, victim):
        def peak(v):
            return np.where(shooters, v, 0).max(1)

        error, dist = pose(xy, direction, victim)
        earlier, _ = pose(old, previous, victim)
        focus = np.exp(-error / 8)
        warm = np.exp(-earlier / 8)
        narrow = np.exp(-error / 3)
        engaged = shooters & (fired <= 8)
        urgency = hp[u, victim] / 100
        extra = np.c_[activity[u, victim], past[u, k] < 999]
        a = np.c_[
            shooters.sum(1),
            urgency,
            urgency <= 0.3,
            peak(hp) / 100,
            peak(np.exp(-dist / 800)),
            peak(activity),
            peak(burst),
            peak(np.exp(-step / 16)),
            peak(np.exp(-before / 12)),
            peak(focus),
            peak(narrow),
            peak(focus * activity),
            peak(warm),
            peak(focus * warm),
            peak(speed),
            speed[u, victim],
            peak(engaged * narrow),
            extra,
        ]
        if j == 0:
            level = np.where(sev[:, 2] == 1, sev[:, 1] / 4, sev[:, 1])
            a = np.c_[a, sev[:, 1:2] / 100, sev[:, 2:], hp[u, p] <= level, hp[u, p] <= 2 * level, hp[u, p] <= 3 * level]
        if j in (1, 2, 4, 5):
            a = np.c_[a, peak(engaged * focus), peak((past <= 128) * focus), peak(activity * warm)]
        if j == 3:
            a = np.c_[a, rr]
        return a

    bank = [block(j, group, target) for j, (group, target) in enumerate(zip(firing, at, strict=True))]
    allowed = np.column_stack([group.any(1) for group in firing])
    held = np.flatnonzero(z["trio"] & z["paired"])
    y = truth[n:]
    print(
        "source shots hits kills", (truth[good.nonzero()[0]] <= 16).sum(0), "held", (y[held] <= 16).sum(0), flush=True
    )
    print(
        "off violations",
        np.sum((truth[:n, :, 0] <= 16) & ~allowed[:n] & good[:, None]),
        "tied",
        ((y[held, :, 2] <= 16).sum(1) > 1).sum(),
        flush=True,
    )
    print(
        "joins",
        np.sum((z["state"][held] == 1) & (z["lead"][held] <= 16)),
        np.sum((z["state"][held] == 2) & (z["lead"][held] <= 16)),
        np.sum(np.isin(z["state"][held], [3, 4]) & (z["lead"][held] <= 16)),
        flush=True,
    )
    print(
        "hit no emission",
        ((truth[:n, :, 1] < truth[:n, :, 0]) & good[:, None]).sum(),
        (y[held, :, 1] < y[held, :, 0]).sum(),
        flush=True,
    )
    assert not ((y[held, :, 2] <= 16).sum(1) > 1).any()
    return dict(n=n, good=good, bank=bank, allowed=allowed, truth=truth, y=y)


def role_fit(v, train, z, wide):
    n = v["n"]
    deadline = z["deadline"]
    raw = {}
    for j, data in enumerate(v["bank"]):
        tr = train[:n] & v["good"] & v["allowed"][:n, j]
        gun, hit, kill = (v["truth"][:n, j] <= 16).T
        early = v["truth"][:n, j, 2] <= 8
        x = design(data, np.r_[tr, np.zeros(len(deadline), bool)])
        fits = [
            logistic(x[:n][sel], response[sel], penalty=64)
            for sel, response in ((tr, gun), (tr & gun, hit), (tr & hit, kill), (tr & kill, early), (tr, kill))
        ]
        weights = np.column_stack(fits)
        for key in ("gated", "direct", "earlier", "no_shots") if wide else ("gated", "direct"):
            test = x[n:]
            if key == "earlier":
                test = test.copy()
                # Apply the older angle in place of current focus.
                test[:, 10] = test[:, 13]
                test[:, 11:13] = 0
                test[:, 14] = 0
                test[:, 17] = 0
                if j in (1, 2, 4, 5):
                    test[:, 20:22] = 0
                if j == 3:
                    test[:, 30] = test[:, 33]
                    test[:, [31, 32, 34]] = 0
            elif key == "no_shots":
                test = test.copy()
                test[:, [6, 7, 8, 9, 12, 17, 18]] = 0
                if j in (1, 2, 4, 5):
                    test[:, [20, 22]] = 0
                if j == 3:
                    test[:, [26, 27, 28, 29, 32]] = 0
            shot, wound, lethal, timing, direct = expit(test @ weights).T
            a = v["allowed"][n:, j].astype(float)
            g = shot * a
            h = g * wound
            k = h * lethal if key != "direct" else a * direct
            one = k * timing * np.minimum(deadline / 8, 1)
            two = k * (1 - timing) * np.clip((deadline - 8) / 8, 0, 1)
            scale = np.minimum(deadline / 16, 1)
            raw.setdefault(key, []).append(np.c_[g * scale, h * scale, one, two])
    return {k: np.stack(a, axis=1) for k, a in raw.items()}


def adjust(x, y, tr):
    # Calibrate intercepts by role on first trios in the training block.
    # A Gaussian prior with precision six on each intercept.
    delta = np.zeros(x.shape[1])
    actual = y[tr].sum(0)

    def rates():
        return x * np.exp(delta) / (1 + x * np.expm1(delta))

    for _ in range(7):
        p = rates()[tr]
        delta += (actual - p.sum(0) - 6 * delta) / ((p * (1 - p)).sum(0) + 6)
    return rates()


def calibrate(raw, v, tr, scope):
    if scope == "raw":
        return raw
    y = v["y"]
    target = np.concatenate(
        [(y[:, :, :2] <= 16), (y[:, :, 2] <= 8)[:, :, None], ((y[:, :, 2] > 8) & (y[:, :, 2] <= 16))[:, :, None]],
        axis=2,
    )
    split = raw.shape
    cal = adjust(raw.reshape(split[0], -1), target.reshape(split[0], -1), tr).reshape(split)
    # Clip flight probabilities to stay above damage and above death.
    total = cal[:, :, 2:].sum(2)
    cal[:, :, 1] = np.maximum(cal[:, :, 1], total)
    cal[:, :, 0] = np.maximum(cal[:, :, 0], cal[:, :, 1])
    return cal


def merge(base, m, matched, mode):
    # Normalize the competing pieces. A different ally's kill is Other.
    parts = m[:, :, 2:].copy()
    if mode == "counter":
        target = parts[:, 3:].sum(1)
        prev = base[:, 6:8]
        target /= target.sum(1, keepdims=True).clip(min=1)
        fit = base * ((1 - target.sum(1)) / (1 - prev.sum(1)))[:, None]
        fit[:, 6:8] = target
    else:
        if mode == "keep_H":
            parts[:, 0] = base[:, :2]
        if mode == "keep_risk":
            parts[:, 3] = base[:, 6:8]
            parts[:, 4:] = 0
        total = parts.sum((1, 2))
        parts /= total.clip(min=1)[:, None, None]
        fit = np.zeros_like(base)
        later = [2, 5, 8, 9]
        remain = base[:, later]
        fit[:, later] = remain * ((1 - total).clip(0) / remain.sum(1).clip(min=1e-10))[:, None]
        fit[:, :2] = parts[:, 0]
        fit[:, 3:5] = parts[:, 1]
        fit[:, 6:8] = parts[:, 3:].sum(1)
        fit[:, 9] += parts[:, 2].sum(1)
    fit[~matched] = base[~matched]
    assert np.isfinite(fit).all() and np.allclose(fit.sum(1), 1) and fit.min() >= -1e-8
    return fit


def model(z, forms, v, cv, prior, wide):
    goal, _ = labels(z)
    masses = {"pair": prior[0]["pair"], "origin": prior[0]["original"]}
    price = {"pair": prior[1]["pair"], "simple": prior[1]["simple"]}
    roles = {}
    n = v["n"]
    a = len(z["r"])

    def save(tab, key, idx, val):
        if key not in tab:
            tab[key] = np.full((a, *val.shape[1:]), np.nan)
        tab[key][idx] = val

    flags = np.c_[z["finish"], goal[:, 2]] * 4.0
    for train, test in zip(*cv, strict=True):
        tr = train[n:] & z["trio"]
        te = test[n:] & z["trio"]
        if not te.any():
            continue
        core = design(forms["core"], tr)
        w = logistic(np.c_[core, flags][tr], z["win"][tr], penalty=56)
        cost = expit((core[te] @ w[:-2])[:, None] + np.r_[w[-2], w[-2], w[-1], 0] * 4)
        raw = role_fit(v, train, z, wide)
        raw["raw"] = raw["gated"]
        for key, f in raw.items():
            u = calibrate(f, v, tr & z["paired"], key)[te]
            save(roles, key, te, u)
            for mode in ("all", "counter", "keep_H", "keep_risk") if key == "gated" else ("all",):
                name = mode if mode != "all" else key
                pred = merge(masses["pair"][te], u, z["paired"][te], mode)
                save(masses, name, te, pred)
                save(price, name, te, (unpack(pred) * cost).sum(1))
    return masses, price, roles


def setup():
    d, e, z, r, y, bank = assemble()
    v = observations(d, e, z, bank)
    forms = features(z, e)
    records(z, e)
    events(z, e)
    signals(z, forms)
    return d, z, r, y, bank, v, forms


def summarize_roles(rows, z, v, roles, scope, idx, split):
    frame = z["frame"]
    names = ["shot", "hit", "kill8", "kill16"]

    def target(x):
        return np.concatenate([x[:, :, :2] <= 16, (x[:, :, 2, None] <= 8), (x[:, :, 2, None] <= 16)], axis=2)

    def prediction(x):
        return np.concatenate([x[:, :, :3], x[:, :, 2:].sum(2, keepdims=True)], axis=2)

    q = idx[z["paired"][idx]]
    reference = target(v["y"][q])
    pred = prediction(roles["gated"][q])
    eligible = v["allowed"][v["n"] :][q]
    for j, role in enumerate(ROLES):
        use = eligible[:, j]
        sub = frame.iloc[q[use]]
        y = reference[use, j]
        p = pred[use, j]
        summarize(rows, sub, "cal_" + role, split, scope, "gated", names, p, y)
        for model in ("earlier", "no_shots", "direct", "raw"):
            raw = prediction(roles[model][q])[use, j]
            summarize(rows, sub, "role_" + role, split, scope, model + "_vs_gated", names, (raw - y) ** 2, (p - y) ** 2)
        print(
            "role",
            role,
            len(sub),
            "counts",
            y.sum(0),
            "pred",
            np.round(p.mean(0), 4),
            "observed",
            np.round(y.mean(0), 4),
            flush=True,
        )


def report(rows, z, v, split, result):
    mass, price, roles = result
    _, goal = labels(z)
    names = [
        "timed_sum",
        "race_sum",
        "helper",
        "killer",
        "interruption",
        "conversion",
        "helper8",
        "interrupt8",
        "interrupt16",
    ]
    scores = {k: metrics(goal, m) for k, m in mass.items()}

    def rates(m):
        return np.c_[m[:, :2].sum(1), m[:, 3:5].sum(1), m[:, :6].sum(1), m[:, 6], m[:, 6:8].sum(1), m[:, 6:9].sum(1)]

    def fast(m):
        return np.c_[m[:, :2].sum(1), m[:, 3:5].sum(1)]

    sets = scopes(z)
    if split == "strict":
        sets["full_time"] = np.flatnonzero(z["trio"] & (z["deadline"] >= 16))
        sets["more_allies"] = np.flatnonzero(z["trio"] & v["allowed"][v["n"] :, 2] & z["paired"])
    frame = z["frame"]
    for scope, q in sets.items():
        if split != "strict" and scope not in ("trio", "first"):
            continue
        sub = frame.iloc[q]
        for name, s in scores.items():
            if name == "gated":
                continue
            if scope != "trio" and name not in ("pair", "direct", "raw", "counter"):
                continue
            cols = np.arange(len(names)) if scope == "trio" else np.array([0, 1, 5, 7, 8])
            summarize(
                rows,
                sub,
                "brier",
                split,
                scope,
                name + "_vs_gated",
                [names[c] for c in cols],
                s[q][:, cols],
                scores["gated"][q][:, cols],
            )
            if scope in ("trio", "first"):
                summarize(
                    rows,
                    sub,
                    "fast",
                    split,
                    scope,
                    name + "_vs_gated",
                    ["helper16", "killer16"],
                    (fast(mass[name][q]) - fast(goal[q])) ** 2,
                    (fast(mass["gated"][q]) - fast(goal[q])) ** 2,
                )
        for name, w in price.items():
            if name == "gated":
                continue
            if scope != "trio" and name not in ("pair", "simple"):
                continue
            summarize(
                rows,
                sub,
                "price",
                split,
                scope,
                name + "_vs_gated",
                ["win"],
                ((w[q] - z["win"][q]) ** 2)[:, None],
                ((price["gated"][q] - z["win"][q]) ** 2)[:, None],
            )
        for name in ("pair", "raw", "gated", "counter"):
            summarize(
                rows,
                sub,
                "calibration",
                split,
                scope,
                name,
                ["helper16", "killer16", "conversion", "interrupt8", "interrupt16", "interruption"],
                rates(mass[name][q]),
                rates(goal[q]),
            )
        if split == "strict":
            print(
                "summary",
                scope,
                len(q),
                len(np.unique(z["r"][q])),
                sub.series.nunique(),
                "prior",
                np.round(rates(mass["pair"][q]).mean(0), 4),
                "gated",
                np.round(rates(mass["gated"][q]).mean(0), 4),
                "actual",
                rates(goal[q]).sum(0),
                flush=True,
            )
            if scope == "trio":
                summarize_roles(rows, z, v, roles, scope, q, split)
                for name, s in scores.items():
                    print(name, np.round(s[q].mean(0), 5), flush=True)
    if split == "strict":
        alerts(rows, z, v, mass, price, roles)


def alerts(rows, z, v, mass, price, roles):
    r = z["r"]
    _, truth = labels(z)
    valid = z["trio"] & z["paired"]
    risk = mass["gated"]

    def example(i):
        f = z["frame"].iloc[i]
        print(
            "example",
            f.series,
            f.demo,
            f["round"],
            "ticks",
            z["start"][i],
            z["t"][i],
            "K H R",
            *(slot(z[a][i]) for a in ("k", "h", "target")),
            "gated K fire hit",
            np.round(roles["gated"][i, 1, :2], 4),
            "other ally",
            np.round(roles["gated"][i, 2, :2], 4),
            "interrupt16",
            np.round([mass[k][i, 6:8].sum() for k in ("pair", "gated")], 4),
            "pred",
            np.round(risk[i], 4),
            "times H K M R O Q",
            v["y"][i].tolist(),
            "case",
            z["state"][i],
            z["lead"][i],
            "win",
            round(price["gated"][i], 4),
            z["win"][i],
            flush=True,
        )

    alarm = [
        ("interrupt16", risk[:, 6:8].sum(1), truth[:, 6:8].any(1), 0.20, z["lead"]),
        ("conversion", risk[:, :6].sum(1), z["finish"], 0.65, z["lead"]),
        ("killer16", risk[:, 3:5].sum(1), truth[:, 3:5].any(1), 0.10, z["lead"]),
    ]
    for j in (1, 2, 4, 5):
        for index, endpoint, threshold in ((0, "shot", 0.6), (1, "hit", 0.2)):
            stamp = v["y"][:, j, index]
            alarm.append((ROLES[j] + "_" + endpoint, roles["gated"][:, j, index], stamp <= 16, threshold, stamp))
    for name, p, goal, cut, clock in alarm:
        idx = np.flatnonzero(valid & (p >= cut))
        order = idx[np.lexsort((-p[idx], z["t"][idx], r[idx]))]
        a = order[np.unique(r[order], return_index=True)[1]]
        good = a[goal[a]]
        bad = a[~goal[a]]
        if not len(a):
            continue
        dt = clock[good]
        row = dict(
            panel="alarm",
            split="strict",
            design="gated",
            scope="first_crossing",
            endpoint=name,
            n=len(a),
            threshold=cut,
            one=p[a].mean(),
            two=len(good) / len(a),
            hits=len(good),
            errors=len(bad),
            rounds=len(np.unique(r[valid])),
            median_s=np.median(dt) / 64 if len(dt) else np.nan,
            lead8=(dt >= 8).sum(),
        )
        print("alarm", row, flush=True)
        rows.append(row)
        if name in ("killer16", "interrupt16", "ally_hit"):
            for sub in (good, bad):
                if len(sub):
                    example(sub[p[sub].argmax()])


def main():
    d, z, r, y, bank, v, forms = setup()
    rows = []
    for split, cv in clocks(d, z, r):
        p = transfer(bank, y, z, cv, False)
        prior = combine(z, forms, cv, {"pair": p["pair"]})
        result = model(z, forms, v, cv, prior, split == "strict")
        report(rows, z, v, split, result)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "arfvedsonitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

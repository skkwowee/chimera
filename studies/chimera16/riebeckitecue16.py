"""Riebeckite. Can the wounded player stop the conversion?

Spectator replay on development only. Reproduce Crocidolite's
1,172 first trios. H damages R after teammate K's gun kill. Observe
the full impact tick with all three still alive. Predict H or K
finishing R by gun, either teammate dying first, or Other. Three
time bins +1..8, +9..16 and later for each of the first three events.
Stop at K's original kill +128 ticks or round end. Ties, other
disposals of R and no resolution are Other. No future length filter.

Transfer a counterattack model from the wider development pool of
24,571 opposing firearm injuries with one hurt report to the victim
on that tick and both players still alive. Include repeated hits.
Estimate the probability R fires, R damages H by gun given a shot,
and R gun-kills H given damage within 16 ticks after impact, through
either participant's death inclusive. A further conditional model
predicts death by +8 given death by +16. Fit on the training side
of each split only. At scoring require the trio still unresolved
just before the event including K's survival. For a scheduled
deadline shorter than 16 ticks, scale shots and hits linearly and
kills linearly within each 8-tick bin, bounded by predicted hits.
The transfer source does not know K. Local fits those heads instead
on matched post-kill cases including repeated hits. Bridge uses
local lethality and timing with the wider shot and hit estimates.
Direct predicts hits and kills without the intermediate conditions.
Hit drops only the shot condition. Isolated trains after 32 ticks
without the same H to R wound. Scores of the reply itself use
1,161 exact matches. The 11 ambiguous trios keep original forecasts
in the full timing and round analyses.

Original is Crocidolite Chain. Estimate the share of interruptions
by +16 from sources other than R killing H, using a logistic fit on
early interruptions in training. Multiply that share into both original
early interruption bins. Add estimates of R killing H in each bin,
cap their total at one and rescale all remaining outcomes proportionally.
Prices use training-only win rates modeled conditional on resolution,
integrated against held forecasts. Simple predicts victory directly
from resources. Direct prices the ungated reply model described above.

Pair has current and prior camera alignment to approximate body
centers from -1 and -17 ticks, movement, distance, health, gun
category, recent shot timing, step reports and damage. No actual
perception, intent, audibility or causal benefit inferred. Zero
reports include missing channels. Blind refits without R alignment
and movement features. Silent omits shot and step reports and their interactions.
Stale substitutes R's earlier aim at scoring. Wrong is a deliberate
stress test using H's heading from R's position. In Matched, compare
R facing H within eight degrees against at least fourteen, same series,
different rounds, same recent R firing indicator, at most 40 HP apart
per player and 0.8 natural log units in range. Require a full scheduled
window. Greedy closest pairs without round reuse, rematch at -17.

Strict excludes teams, event and map. Teams allows map. Maps omits map
only. Intervals use 10,000 whole-series resamples with predictions
fixed. First is earliest eligible trio per round. Fresh means no H shot
in 32 preceding ticks. Quiet intersects Akaganeite's earlier question.
Overlapping comparisons are exploratory. Loss differences favor second
when positive. Alerts use first crossing per round, breaking ties by
highest score. Median lead is seconds on hits. Retrospective examples.
"""

import numpy as np
import pandas as pd
from crocidolitecue16 import (
    OUT,
    binary,
    broad,
    design,
    events,
    expit,
    features,
    first_trio,
    groups,
    labels,
    logistic,
    metrics,
    outcomes,
    records,
    scopes,
    signals,
    slot,
    split_mass,
    summarize,
    unpack,
    window,
)


def response(e, r, t, h, opp, limit):
    # Fire, damage and kill by the wounded player against the helper.
    i, ev = window(e, r, t, np.minimum(limit, 16))
    _, tick, src, dst, g, kind, amount = ev.T
    dt = tick - t[i]

    def first(mask):
        a = np.full(len(r), 999)
        np.minimum.at(a, i[mask], dt[mask])
        return a

    death = first((kind == 1) & ((dst == h[i]) | (dst == opp[i])))
    good = (dt <= death[i]) & (src == opp[i]) & (g == 1)
    a = first(good & (kind == 2))
    b = first(good & (kind == 0) & (dst == h[i]) & (amount > 0))
    c = first(good & (kind == 1) & (dst == h[i]))
    print(
        "response",
        len(r),
        "counts",
        [(int((v <= 8).sum()), int((v <= 16).sum())) for v in (a, b, c)],
        "nesting",
        (b < a).sum(),
        (c < b).sum(),
        flush=True,
    )
    assert (c >= b).all() and (b >= a).all()
    return np.c_[a, b, c]


def pool(d, e):
    # Read only the two pre-impact frames and event identity.
    with np.load(OUT / "alltrain-local.npz") as data:
        r, t, h, p, x = (data[k] for k in ("r", "tick", "i", "j", "pose"))
    frame = d.iloc[r].reset_index(drop=True)
    for (series, demo), idx in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as file:
            start = file["rounds"][:, 0]
        t[idx] += start[frame["round"].to_numpy()[idx] - 1]
    sev = np.load(OUT / "allseverity-local.npy")
    i, ev = window(e, r, t - 1, 1)
    dead = (ev[:, 5] == 1) & (ev[:, 3] == h[i])
    live = (sev[:, 0] > 0) & (np.bincount(i[dead], minlength=len(t)) == 0)
    r, t, h, p, x, sev = (v[live] for v in (r, t, h, p, x, sev))
    return r, t, h, p, x, sev


def alignment(pair, actor, target, stride):
    x = pair[:, stride]
    a = np.arange(len(actor))
    diff = x[a, target, :3] - x[a, actor, :3]
    diff[:, 2] -= 16
    yaw, pitch = np.deg2rad(x[a, actor, 3:5]).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    dist = np.linalg.norm(diff, axis=1).clip(1)
    angle = np.rad2deg(np.arccos(((aim * diff).sum(1) / dist).clip(-1, 1)))
    return angle, dist


def cues(v, e):
    r, t, h, p, x, sev = v
    n = len(r)
    a = np.arange(n)
    i, ev = window(e, r, t - 64, 64)
    _, tick, src, dst, g, kind, amount = ev.T
    dt = t[i] - tick
    shot = (kind == 2) & (g == 1)
    hurt = (kind == 0) & (amount > 0)
    own = src == p[i]
    hit = hurt & own & (g == 1) & (dst == h[i])

    def recent(mask):
        out = np.full(n, 999)
        np.minimum.at(out, i[mask], dt[mask])
        return out

    def total(mask, val):
        return np.bincount(i[mask], val[mask], minlength=n)

    # Prior shot timing, approach and focus of the wounded player.
    aim, dist = alignment(x, p, h, 0)
    prev, _ = alignment(x, p, h, 1)
    back, _ = alignment(x, h, p, 0)
    moved = np.linalg.norm(x[a, 0, p, :3] - x[a, 1, p, :3], axis=1)
    motion = np.linalg.norm(x[a, 0, h, :3] - x[a, 1, h, :3], axis=1)
    away = (x[a, 0, h, :3] - x[a, 0, p, :3]) / dist[:, None]
    s = x[a, 0, h, :3] - x[a, 1, h, :3]
    lateral = np.linalg.norm(s - away * (s * away).sum(1)[:, None], axis=1)
    last = recent(shot & own)
    before = recent(shot & own & (dt > last[i]))
    burst = (before - last <= 8) & (last <= 8)
    follow = recent(hit)
    wound = total(hit & (dt == follow[i]), amount)
    health = (x[a, 0, h, 5] - total(hurt & (dt == 0) & (dst == h[i]), amount)).clip(1, 100)
    # Reward surviving health against the observed wound magnitude.
    base = np.c_[
        health / 100,
        sev[:, 0] / 100,
        sev[:, 1] / 100,
        sev[:, 2:],
        np.exp(-dist / 700),
        np.exp(-back / 8),
        np.exp(-follow / 16),
        wound.clip(0, 100) / 100,
        health <= wound,
        health <= 25,
        health <= 50,
    ]
    shots = np.c_[
        np.exp(-last / 12),
        last <= 1,
        last <= 6,
        burst,
        np.exp(-before / 12),
        np.exp(-recent((kind == 3) & own) / 16),
        total(shot & own & (dt <= 32), np.ones_like(dt)) / 6,
        np.exp(-recent(shot & (src == h[i]) & (dt > 0)) / 16),
    ]

    def block(angle, first, moving):
        tight = np.exp(-angle / 4)
        return np.c_[
            np.exp(-angle / 25),
            tight,
            tight * burst,
            tight * (last <= 8),
            np.exp(-first / 10),
            np.exp(-angle / 10) * np.exp(-first / 10),
            moving.clip(0, 90) / 60,
            motion.clip(0, 90) / 60,
            lateral.clip(0, 90) / 60,
        ]

    detail = block(aim, prev, moved)
    clean = recent(hurt & (src == h[i]) & (dst == p[i]) & (dt > 0) & (g == 1)) > 32
    full = np.c_[base, shots, detail]
    assert np.isfinite(full).all()
    return dict(
        clean=clean,
        pos=x,
        full=full,
        base=base,
        shots=shots,
        detail=detail,
        aim=aim,
        fired=last <= 8,
        health=health,
        dist=dist,
    )


def assemble():
    d, e, z = broad()
    outcomes(z, e)
    first_trio(z, e)
    v = pool(d, e)
    r, t, h, p, x, sev = v
    y = response(e, r, t, h, p, np.full(len(r), 16))
    z["resp"] = response(e, z["r"], z["t"], z["h"], z["target"], np.minimum(z["deadline"], z["lead"]))
    a = pd.MultiIndex.from_arrays([r, t, h, p])
    b = pd.MultiIndex.from_arrays([z[k] for k in ("r", "t", "h", "target")])
    idx = a.get_indexer(b)
    exact = idx >= 0
    z.update(paired=exact, index=idx)
    print(
        "joined",
        exact.sum(),
        "trio",
        exact[z["trio"]].sum(),
        "direct deaths",
        np.sum(z["resp"][z["trio"], 2] <= 16),
        flush=True,
    )
    bank = cues(v, e)
    print("bank", bank["full"].shape, flush=True)
    x = bank.pop("pos")[idx]
    u = np.arange(len(idx))
    # Fixed H and R positions. Exchange only aim direction.
    rr = z["target"]
    stale = x.copy()
    stale[u, 0, rr, 3:5] = x[u, 1, rr, 3:5]
    wrong = x.copy()
    wrong[u, 0, rr, 3:5] = x[u, 0, z["h"], 3:5]
    bank["controls"] = {}
    for name, a in (("stale", stale), ("wrong", wrong)):
        base = bank["full"][idx].copy()
        theta, _ = alignment(a, rr, z["h"], 0)
        tight = np.exp(-theta / 4)
        old, _ = alignment(a, rr, z["h"], 1)
        base[:, -9] = np.exp(-theta / 25)
        base[:, -8] = tight
        base[:, -7] = tight * bank["shots"][idx, 3]
        base[:, -6] = tight * bank["fired"][idx]
        base[:, -4] = np.exp(-theta / 10) * np.exp(-old / 10)
        bank["controls"][name] = base
    return d, e, z, r, y, bank


def clocks(d, z, r):
    all_r = np.r_[r, z["r"]]
    yield from groups(d, dict(frame=d.iloc[all_r].reset_index(drop=True), r=all_r))


def trial(x, y, tr, u, penalty=72):
    return expit(x[u] @ logistic(x[tr], y[tr], penalty=penalty))


def transfer(bank, y, z, cv, wide):
    # Estimate a paired reply on any nonlethal wound and transfer it
    # to held first trios. Fit each held block independently.
    n = len(y)
    m = len(z["r"])
    a, b, c = (y <= 16).T
    v = z["resp"]
    share = np.minimum(z["deadline"] / 16, 1)
    cap = np.minimum(z["deadline"] / 8, 1)
    tail = np.clip((z["deadline"] - 8) / 8, 0, 1)
    risks = {}
    full = bank["full"]
    banks = dict(pair=full)
    if wide:
        banks.update(
            blind=np.c_[bank["base"], bank["shots"]],
            silent=np.c_[bank["base"], bank["detail"][:, [0, 1, 4, 5, 6, 7, 8]]],
        )

    def save(name, idx, g, h, k, p):
        if name not in risks:
            risks[name] = np.full((m, 4), np.nan)
        kill16 = np.minimum(h * share[idx], k * (p * cap[idx] + (1 - p) * tail[idx]))
        risks[name][idx] = np.c_[g * share[idx], h * share[idx], np.minimum(kill16, k * p * cap[idx]), kill16]

    for train, test in zip(*cv, strict=True):
        tr = train[:n]
        te = test[n:] & z["trio"] & z["paired"]
        if not te.any():
            continue
        u = z["index"][te]
        for name, data in banks.items():
            x = design(data, tr)
            weights = [
                logistic(x[mask], outcome[mask], penalty=72)
                for outcome, mask in ((a, tr), (b, tr & a), (c, tr & b), (y[:, 2] <= 8, tr & c))
            ]
            g, h, k, now = expit(x[u] @ np.column_stack(weights)).T
            save(name, te, g, g * h, g * h * k, now)
            if name == "pair":
                fitted = np.column_stack(weights)
                direct = trial(x, c, tr, u)
                hit = trial(x, b, tr, u)
                save("direct", te, g, hit, direct, now)
                save("hit", te, g, hit, hit * k, now)
        if wide:
            # Matched role, controls retain the same fitted response
            # function but stale or misdirected aim at application.
            for name, changed in bank["controls"].items():
                center = full[tr].mean(0)
                scale = full[tr].std(0).clip(0.025)
                vte = np.c_[np.ones(len(u)), ((changed[te] - center) / scale).clip(-5, 5)]
                g, h, k, now = expit(vte @ fitted).T
                save(name, te, g, g * h, g * h * k, now)
            isolated = tr & bank["clean"]
            x = design(full, isolated)
            g, h, k, now = [
                trial(x, outcome, mask, u)
                for outcome, mask in ((a, isolated), (b, isolated & a), (c, isolated & b), (y[:, 2] <= 8, isolated & c))
            ]
            save("isolated", te, g, g * h, g * h * k, now)
        fired = v[:, 0] <= 16
        wounded = v[:, 1] <= 16
        killed = v[:, 2] <= 16
        own = train[n:] & z["paired"]
        x = design(full[z["index"]], own)
        ix = np.flatnonzero(te)
        g = trial(x, fired, own, ix)
        h = trial(x, wounded, own & fired, ix)
        k = trial(x, killed, own & wounded, ix)
        now = trial(x, v[:, 2] <= 8, own & killed, ix)
        risks.setdefault("local", np.full((m, 4), np.nan))[te] = np.c_[
            g, g * h, g * h * k * np.where(z["deadline"][te] <= 8, 1, now), g * h * k
        ]
        # Borrow discharge and accuracy across all encounters,
        # refit chance and timing of the lethal interruption locally.
        g1, h1 = risks["pair"][te, :2].T
        risks.setdefault("bridge", np.full((m, 4), np.nan))[te] = np.c_[
            g1, h1, h1 * k * np.where(z["deadline"][te] <= 8, 1, now), h1 * k
        ]
    return risks


def combine(z, forms, cv, risks):
    g, goal = labels(z)
    n = len(g)
    flag = g[:, 2]
    win = z["win"]
    fail16 = flag & (z["lead"] <= 16)
    again = z["again"] <= 8
    shot = z["gun"] <= 8
    other = fail16 & (z["resp"][:, 2] > 16)
    assert (fail16[z["resp"][:, 2] <= 16]).all()
    # Estimate residual interventions conditional on any early loss.
    u = np.arange(n)
    k, h = z["k"], z["h"]
    hp = z["x"][:, :, 5]
    residual = np.c_[
        z["h_aligned"],
        z["k_aligned"],
        hp[u, h] / 100,
        hp[u, k] / 100,
        z["shots"][u, z["target"], 0] <= 8,
        z["lag"] == 0,
        forms["angles"][:, 54 + 8],
        forms["angles"][:, 69 + 8],
    ]
    masses = {}
    costs = {}

    def save(store, name, idx, value):
        store.setdefault(name, np.full((n, *value.shape[1:]), np.nan))[idx] = value

    for train, test in zip(*cv, strict=True):
        full = train[-n:]
        tr = full & z["trio"]
        te = test[-n:] & z["trio"]
        if not te.any():
            continue
        base = design(forms["core"], tr)
        context = design(forms["angles"], full)
        tap = design(forms["trigger"], tr)
        old = split_mass(g, z["lead"], context, full, te)
        truth = np.c_[z["finish"], flag].astype(float) * 4
        coef = logistic(np.c_[base, truth][tr], win[tr], penalty=56)
        cond = expit((base[te] @ coef[:-2])[:, None] + np.r_[coef[-2], coef[-2], coef[-1], 0] * 4)
        save(costs, "simple", te, binary(base, win, tr, te, 56))
        trigger = binary(tap, shot, tr, te, 56) * binary(tap, again, tr & shot, te, 56)
        same = full & again
        lethal = design(forms["lethal"], same)
        early = trigger * binary(lethal, goal[:, 0], same, te, 12)
        base_mass = old * ((1 - early) / (1 - old[:, 0]))[:, None]
        base_mass[:, 0] = early
        save(masses, "original", te, base_mass)
        save(costs, "original", te, (unpack(base_mass) * cond).sum(1))
        q = binary(design(residual, full), other, full & fail16, te, 24)
        left = base_mass[:, 6:8]
        spare = q[:, None] * left
        for key, values in risks.items():
            by8, by16 = values[te, 2:].T
            both = np.c_[by8, by16 - by8] + spare
            both /= both.sum(1, keepdims=True).clip(min=1)
            both[~z["paired"][te]] = left[~z["paired"][te]]
            m = base_mass * ((1 - both.sum(1)) / (1 - left.sum(1)))[:, None]
            m[:, 6:8] = both
            assert np.allclose(m.sum(1), 1) and (m >= -1e-9).all()
            save(masses, key, te, m)
            save(costs, key, te, (unpack(m) * cond).sum(1))
    return masses, costs


def response_goals(z):
    clock = z["resp"]
    return np.c_[clock[:, 0] <= 16, clock[:, 1] <= 16, clock[:, 2] <= 8, clock[:, 2] <= 16]


def matched(z, bank, pred, rows):
    # Same series, different rounds. Greedy matching without reuse.
    a = np.flatnonzero(z["trio"] & z["paired"] & (z["deadline"] >= 16))
    series = z["frame"].series.to_numpy()[a]
    ix = z["index"][a]
    age = bank["fired"][ix]
    g = bank["health"][ix]
    hp = z["after"][a]
    gap = np.log(bank["dist"][ix].clip(32))
    v = np.c_[response_goals(z), pred["pair"]]
    for name, angle in (("now", bank["aim"][ix]), ("stale", -10 * np.log(bank["detail"][ix, 4].clip(1e-12)))):
        u, w = np.where(
            (angle[:, None] <= 8)
            & (angle[None, :] >= 14)
            & (series[:, None] == series[None, :])
            & (age[:, None] == age[None, :])
        )
        near = np.abs(gap[u] - gap[w])
        hurt = np.abs(g[u] - g[w])
        enemy = np.abs(hp[u] - hp[w])
        eligible = (z["r"][a[u]] != z["r"][a[w]]) & (near <= 0.8) & (hurt <= 40) & (enemy <= 40)
        used = set()
        pairs = []
        for j in np.argsort(near + hurt / 40 + enemy / 40):
            if not eligible[j]:
                continue
            left, right = a[u[j]], a[w[j]]
            r1, r2 = z["r"][[left, right]]
            if r1 in used or r2 in used:
                continue
            used.update((r1, r2))
            pairs.append((left, right))
        if not pairs:
            continue
        left, right = np.array(pairs).T
        keys = ("shoot", "hit", "kill8", "kill16")
        summarize(
            rows,
            z["frame"].iloc[left],
            "matched",
            "strict",
            "different_rounds",
            name,
            [*keys, *("pred_" + k for k in keys)],
            v[left],
            v[right],
        )
        print("matched", name, len(left), np.round(v[left].mean(0), 4), np.round(v[right].mean(0), 4), flush=True)


def report(z, bank, pred, mass, cost, split, rows):
    _, goal = labels(z)
    reply = response_goals(z)
    frame = z["frame"]
    scores = {k: metrics(goal, v) for k, v in mass.items()}
    aim = ("shoot", "hit", "kill8", "kill16")
    keys = (
        "timed_sum",
        "race_sum",
        "helper",
        "killer",
        "interrupt",
        "conversion",
        "helper8",
        "interrupt8",
        "interrupt16",
    )
    sets = scopes(z)
    if split == "strict":
        sets["full_time"] = np.flatnonzero(z["trio"] & (z["deadline"] >= 16))
    for scope, idx in sets.items():
        if split != "strict" and scope not in ("trio", "first"):
            continue
        paired = idx[z["paired"][idx]]

        def emit(panel, design, endpoints, a, b, q=idx, scope=scope):
            summarize(rows, frame.iloc[q], panel, split, scope, design, endpoints, a[q], b[q])

        for name, values in pred.items():
            if name == "pair":
                continue
            if scope != "trio" and name not in ("local", "direct", "bridge", "stale", "silent"):
                continue
            emit("reply", name + "_vs_pair", aim, (values - reply) ** 2, (pred["pair"] - reply) ** 2, paired)
        for name, v in scores.items():
            if name == "pair" or (scope != "trio" and name not in ("original", "local", "bridge")):
                continue
            selection = [0, 1, 4, 5, 7, 8] if scope == "trio" else [0, 5, 7, 8]
            emit(
                "brier", name + "_vs_pair", [keys[j] for j in selection], v[:, selection], scores["pair"][:, selection]
            )
        emit("brier", "original_vs_bridge", keys, scores["original"], scores["bridge"])
        for name in ("original", "simple", "direct", "bridge"):
            emit(
                "price",
                name + "_vs_pair",
                ["win"],
                ((cost[name] - z["win"]) ** 2)[:, None],
                ((cost["pair"] - z["win"]) ** 2)[:, None],
            )
        if split != "strict":
            continue
        for name in ("pair", "local", "bridge"):
            emit("calibration", name, aim, pred[name], reply, paired)
        for name in ("original", "pair", "bridge"):

            def rates(x):
                return np.c_[x[:, :6].sum(1), x[:, 6], x[:, 6:8].sum(1), x[:, 6:9].sum(1)]

            emit(
                "timing", name, ["conversion", "interrupt8", "interrupt16", "interrupt"], rates(mass[name]), rates(goal)
            )
        print(
            "summary",
            scope,
            len(idx),
            len(paired),
            len(np.unique(z["r"][idx])),
            frame.iloc[idx].series.nunique(),
            reply[paired].sum(0),
            np.round(pred["pair"][paired].mean(0), 4),
            flush=True,
        )
        if scope == "trio":
            for name, v in scores.items():
                print(
                    name,
                    np.round(v[idx].mean(0), 5),
                    round(np.mean((cost[name][idx] - z["win"][idx]) ** 2), 6),
                    flush=True,
                )
    if split == "strict":
        matched(z, bank, pred, rows)
        alarms(z, pred, mass, cost, rows)


def alarms(z, pred, mass, cost, rows):
    r = z["r"]
    y = response_goals(z)
    times = z["resp"]
    paired = z["trio"] & z["paired"]
    opp = pred["pair"]
    win = cost["pair"]
    interrupted = labels(z)[0][:, 2] & (z["lead"] <= 16)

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
            "slots K H R",
            *(slot(z[a][i]) for a in ("k", "h", "target")),
            "R fire hit kill8 kill16",
            np.round(opp[i], 4),
            "original new",
            np.round([mass[s][i, 6:8].sum() for s in ("original", "pair")], 4),
            "times",
            times[i],
            "state",
            z["state"][i],
            "dt",
            z["lead"][i],
            "win",
            round(win[i], 4),
            z["win"][i],
            flush=True,
        )

    for tag, p, target, clock, threshold in (
        ("shoot", opp[:, 0], y[:, 0], times[:, 0], 0.8),
        ("hit", opp[:, 1], y[:, 1], times[:, 1], 0.5),
        ("kill16", opp[:, 3], y[:, 3], times[:, 2], 0.25),
        ("interrupt16", mass["pair"][:, 6:8].sum(1), interrupted, z["lead"], 0.2),
        ("conversion", mass["pair"][:, :6].sum(1), z["finish"], z["lead"], 0.65),
    ):
        a = np.flatnonzero(paired & (p >= threshold))
        order = a[np.lexsort((-p[a], z["t"][a], r[a]))]
        idx = order[np.unique(r[order], return_index=True)[1]]
        yes = idx[target[idx]]
        no = idx[~target[idx]]
        if not len(yes):
            continue
        dt = clock[yes]
        row = dict(
            panel="alarm",
            split="strict",
            scope="first_crossing",
            design="pair",
            endpoint=tag,
            n=len(idx),
            one=p[idx].mean(),
            two=len(yes) / len(idx),
            hits=len(yes),
            errors=len(no),
            threshold=threshold,
            rounds=len(np.unique(r[paired])),
            median_s=np.median(dt) / 64,
            lead8=(dt >= 8).sum(),
        )
        rows.append(row)
        print("alert", row, flush=True)
        if tag in ("kill16", "interrupt16", "conversion"):
            for subset in (yes, no, yes[dt >= 10]):
                if len(subset):
                    example(subset[np.argmax(p[subset])])


def main():
    d, e, z, r, y, bank = assemble()
    forms = features(z, e)
    records(z, e)
    events(z, e)
    signals(z, forms)
    rows = []
    for split, cv in clocks(d, z, r):
        p = transfer(bank, y, z, cv, split == "strict")
        mass, cost = combine(z, forms, cv, p)
        report(z, bank, p, mass, cost, split, rows)
        print("completed", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "riebeckitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

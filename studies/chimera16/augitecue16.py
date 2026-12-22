"""Augite. Once an outside shooter causes damage, who gets hit?

Development-only spectator study after K's gun kill and H's first
nonlethal firearm wound to R. H is K's teammate. Keep Aegirine's
outside actors (everyone alive except H, K and R). Predict through
the first trio death inclusive, at most +16 ticks or K's kill +128,
with round end stopping observations. No future exposure filter.
A firearm report does not identify a target. Observe the first
enemy damaged by each actor. Share credit for same-tick ties.

At impact use Aegirine's firing, footstep and damage history, and
poses from -1 and -17 ticks. Head and chest rays assume standing and
approximate smoke. These are estimates, not claims of perception.
Transfer from fresh development injuries (no matching direct wound
in preceding 32 ticks). Fit on training folds only, including scaling.
Strict omits teams, event and map. Teams allows map. Maps excludes map
alone. First means the first eligible trio per round. Multiple requires
more than one possible recipient. Scores weight actors equally except
in death panels, which weight trios equally. Conditioned scores use
only observed damage and cannot measure the ability to predict damage.

Choice retains Aegirine's shot and any-damage heads. Divide the total
damage probability among living opponents with a masked conditional
logit. Joint uses one masked logit conditional on shooting with an
additional no-damage class. Cross uses Joint's damage mass and Choice's
allocation. Track keeps Choice's allocation but fits damage given a
shot using the best-aligned rival, standing upper-body aim error in
world units now and after six ticks of relative linear extrapolation.
Renorm rescales Aegirine's two location heads, dividing
non-anchor probability equally across alternatives. Anchor means R for
K's allies and H for R's allies. Any_hit compares to Aegirine's original
marginal labels, which also include secondary recipients. Aim uses
inverse squared angle weights with a three-degree offset. Blind refits
without rays, Stale substitutes earlier aim at scoring, Wrong cycles
opponent features except role and HP, Off_clock exchanges teammate
report histories as in Aegirine. Uniform weights opponents equally.

Fit a logistic lethality head on first recipients. Sum named death risks
for R, H, K across outside shooters and renormalize if above one. K_traded
includes R killing K from a separate logistic fit, capped at one. Compare
to one aggregate direct logistic model using Arfvedsonite's Loss inputs.
Both R-to-K and aggregate fits use all eligible source impacts and a
training-only trio intercept adjustment. Reported risks are short-term
forecasts, not causal conclusions. Positive loss differences favor Choice.
Intervals use 10,000 fixed-forecast series resamples, exploratory. Alarms
take the first crossing by round then highest pair probability. Count
a tied top hit as correct there. Lead in seconds on hits. Examples
selected after scoring.
"""

import numpy as np
import pandas as pd
from aegirinecue16 import (
    OUT,
    adjust,
    assemble,
    clocks,
    data,
    expit,
    history,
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
from scipy.optimize import minimize
from scipy.special import softmax


def labels(e, r, t, h, k, p, limit, o):
    i, a = window(e, r, t, np.minimum(limit, 16))
    _, tick, src, dst, g, b, amount = a.T
    dt = tick - t[i]
    death = (b == 1) & ((dst == k[i]) | (dst == h[i]) | (dst == p[i]))
    stop = np.full(len(r), 999)
    np.minimum.at(stop, i[death], dt[death])
    valid = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (g == 1) & (dt <= stop[i])
    hit = valid & (b == 0) & (amount > 0)
    lethal = valid & (b == 1)

    def matrix(mask):
        out = np.full((len(r), 10, 10), 999, np.int16)
        np.minimum.at(out, (i[mask], src[mask], dst[mask]), dt[mask])
        return out

    wound = matrix(hit)
    kills = matrix(lethal)
    ax = o["row"], o["actor"]
    m = wound[ax]
    first = m.min(1)
    np.testing.assert_array_equal(first, o["y"][:, 1])
    mark = (m == first[:, None]) & (m <= 16)
    y = mark / mark.sum(1, keepdims=True).clip(1)
    death = kills[ax] <= 16
    assert not (death & (m > 16)).any()
    k_loss = kills[np.arange(len(p)), p, k] <= 16
    return y, death, k_loss


def inventory(d, e, z, o):
    r, t, h, p, x, sev = pool(d, e)
    k, hp, last, _, _, step, wounds = history(e, r, t, h, p, x, sev)
    n = len(r)
    ids = np.r_[np.arange(n), z["index"]]
    k = np.r_[k, z["k"]]
    r, t, h, p, hp, x, last, step, wounds = (a[ids] for a in (r, t, h, p, hp, x, last, step, wounds))
    limit = np.r_[np.full(n, 16), z["deadline"]]
    y, death, k_loss = labels(e, r, t, h, k, p, limit, o)
    a = o["row"]
    actor = o["actor"]
    own = a >= n
    target = o["target"]
    cand = np.arange(10)[None, :]
    enemy = (hp[a] > 0) & (actor[:, None] // 5 != cand // 5)
    anchor = cand == target[:, None]
    killer = (cand == k[a, None]) & enemy
    assert not (anchor & ~enemy).any() and not ((y > 0) & ~enemy).any()
    print(
        "damage counts; ties; recipient K; death mismatch",
        [
            (
                int(m.sum()),
                int((y[m] > 0).sum()),
                int((y[m] * killer[m]).sum()),
                int(death[m].sum()),
                int((death[m] & (y[m] == 0)).sum()),
            )
            for m in (~own, own)
        ],
        flush=True,
    )
    for m in (own & o["friendly"], own & ~o["friendly"]):
        print(
            "recipients, death",
            [
                (int((y[m] * j[m]).sum()), int((death[m] & j[m]).sum()))
                for j in (anchor, killer, enemy & ~anchor & ~killer)
            ],
            flush=True,
        )
    xyz, forward = position(x, 0)
    old, previous = position(x, 1)

    def angle(u, f):
        v = u[a] - u[a, actor, None, :]
        v[:, :, 2] -= 16
        dist = np.linalg.norm(v, axis=2).clip(1)

        def cos(b):
            return np.rad2deg(np.arccos((b.sum(2) / dist).clip(-1, 1)))

        return cos(v * f[a, actor, None, :]), dist, cos(-v * f[a])

    aim, dist, incoming = angle(xyz, forward)
    oldaim, _, _ = angle(old, previous)
    watch = o["lanes"]
    echo = np.exp(-wounds[a, actor] / 16)
    harm = np.exp(-wounds[a, :, actor] / 16)
    fire = np.exp(-last[a] / 12)
    gun = np.exp(-last[a, actor, None] / 12)
    move = np.linalg.norm(xyz - old, axis=2).clip(0, 80)[a] / 64
    danger = np.exp(-incoming / 12)
    recent = np.exp(-oldaim / 8)
    alive = hp[a] / 100
    static = np.stack(
        [
            anchor,
            killer,
            alive,
            np.exp(-dist / 800),
            recent,
            danger,
            danger * fire,
            fire,
            np.exp(-step[a] / 16),
            move,
            echo,
            harm,
        ],
        2,
    )

    def pose(g):
        good = np.exp(-g / 8)
        return np.stack([np.exp(-g / 3), good, np.exp(-g / 26), good * gun, good * recent, watch, watch * good], 2)

    bank = np.concatenate([static, pose(aim)], 2)
    stale = np.concatenate([static, pose(oldaim)], 2)
    hit = np.stack(
        [
            alive,
            alive < 0.35,
            alive < 0.6,
            echo,
            harm,
            fire,
            np.exp(-dist / 700),
            np.exp(-aim / 3),
            watch,
            np.exp(-aim / 8) * gun,
            anchor,
            killer,
            gun + 0 * alive,
            move,
        ],
        2,
    )
    sightline = motion(xyz, old, forward, a, actor, enemy, watch, aim, oldaim)
    return dict(
        sightline=sightline,
        y=y,
        death=death,
        k_loss=k_loss,
        enemy=enemy,
        anchor=anchor,
        killer=killer,
        bank=bank,
        stale=stale,
        hit=hit,
        aim=aim,
        orig=k[a],
    )


def motion(xyz, old, forward, a, actor, enemy, watch, aim, oldaim):
    # Distance from an unchanged aim ray to the head or upper body axis
    # now and after six ticks of relative linear extrapolation.
    r = xyz[a] - xyz[a, actor, None, :]
    earlier = old[a] - old[a, actor, None, :]
    direction = forward[a, actor, None, :]

    def offset(g):
        t = np.maximum((g * direction).sum(2), 0.0)
        d = g - direction * t[:, :, None]
        d[:, :, 2] -= d[:, :, 2].clip(0, 28)
        return np.linalg.norm(d, axis=2)

    raw = offset(r)
    ahead = offset(r + (r - earlier) * 0.375)
    near = np.exp(-raw / 28)
    after = np.exp(-ahead / 28)
    ready = np.exp(-aim / 3)
    settle = np.exp(-oldaim / 6)
    return (
        np.stack([near, np.exp(-raw / 9), after, after * near, watch * near, ready * settle], axis=2)
        * enemy[:, :, None]
    )


def setup():
    d, e, z, r, y, b = assemble()
    v = observations(d, e, z, b)
    o = data(d, e, z, b, v)
    w = inventory(d, e, z, o)
    print("ready", flush=True)
    return d, z, r, v, o, w


def choice(x, y, enemy, penalty, noise=None):
    # Masked conditional logit. A miss adds a zero-utility class.
    accept = x[enemy]
    mean = accept.mean(0)
    sigma = accept.std(0).clip(0.04)

    def scale(a):
        return ((a - mean) / sigma).clip(-5, 5)

    u = scale(accept)
    label = y[enemy]
    c = len(enemy)
    ax = np.where(enemy)
    allow = noise is not None
    if allow:
        bias, standard = transform(noise, np.arange(c))
        u = np.c_[u, bias[ax[0]]]

    def calc(coef):
        logits = np.full((c, 10 + int(allow)), -np.inf)
        logits[ax] = u @ coef
        if allow:
            logits[:, -1] = 0
        peak = logits.max(1)
        m = np.exp(logits - peak[:, None])
        den = m.sum(1)
        prob = m[ax] / den[ax[0]]
        value = (np.log(den) + peak).sum() - label @ logits[ax] + 0.5 * penalty * (coef @ coef)
        grad = u.T @ (prob - label) + penalty * coef
        return value, grad

    fit = minimize(calc, np.zeros(u.shape[1]), method="L-BFGS-B", jac=True, options=dict(maxiter=125, ftol=1e-7))
    assert fit.success, fit.message

    def apply(v, valid, context=None):
        logits = scale(v) @ fit.x[: x.shape[2]]
        if allow:
            extra = standard(context) @ fit.x[x.shape[2] :]
            logits = np.c_[logits + extra[:, None], np.zeros(len(v))]
            valid = np.c_[valid, np.ones(len(v), bool)]
        return softmax(np.where(valid, logits, -np.inf), axis=1)[:, :10]

    return apply


def scopes(o, w):
    n = o["n"]
    q = np.flatnonzero(o["row"] >= n)
    b = w["bank"][q]
    alt = b.copy()
    mask = w["enemy"][q]
    sid, pid = np.where(mask)
    loc = np.roll(pid, -1)
    _, start, count = np.unique(sid, return_index=True, return_counts=True)
    loc[start + count - 1] = pid[start]
    alt[sid, pid, 3:] = b[sid, loc, 3:]
    return q, alt


def roles(v, w, train, test, z):
    # Trade estimate for R killing K. Score separately then combine
    # with losses of K to the outside players. Fit a second estimate
    # of K falling to anyone with the previous aggregate feature set.
    n = v["n"]
    use = train[:n] & v["good"]
    valid = train[n:] & z["trio"] & z["paired"]
    overall = v["truth"][:, 5, 2] <= 16
    risk = []
    for x, y in ((v["bank"][5], overall), (np.c_[v["bank"][3], v["bank"][5]], w["k_loss"])):
        u, standard = transform(x[:n], use)
        theta = logistic(u, y[:n][use], penalty=64)
        p = expit(standard(x[n:]) @ theta) * np.minimum(z["deadline"] / 16, 1)
        risk.append(adjust(p[:, None], y[n:, None], valid)[test, 0])
    return np.column_stack(risk)


def fit(z, v, o, w, cv, wide):
    n = o["n"]
    a = o["row"]
    q, wrong = scopes(o, w)
    own = a[q] - n
    stored = {}
    trade = np.full((len(z["t"]), 2), np.nan)
    enemy = w["enemy"]
    y = w["y"]
    hp = w["hit"]
    b = w["bank"]
    hit = o["y"][:, 1] <= 16
    fired = o["y"][:, 0] <= 16
    noise = np.c_[o["bank"][:, :5], o["bank"][:, 5:12], o["bank"][:, 23:28]]
    view = w["sightline"]
    # Most aligned candidate rather than independent maxima across features.
    front = (view[:, :, 0] + view[:, :, 2] + b[:, :, 13] * enemy).argmax(1)
    ix = np.arange(len(front)), front
    barrel = np.c_[noise, b[ix], view[ix], view.max(1)]
    for train, test in zip(*cv, strict=True):
        tr = train[a] & (a < n)
        te = test[a] & (a >= n)
        if not te.any():
            continue
        test_rows = test[n:] & z["trio"] & z["paired"]
        trade[test_rows] = roles(v, w, train, test_rows, z)
        pos = te[q]

        def store(name, values, pos=pos):
            if name not in stored:
                stored[name] = np.full((len(q), *values.shape[1:]), np.nan)
            stored[name][pos] = values

        g = learn(o["bank"], o["y"], tr, te, o["limit"], [o["wrong"]] if wide else [])
        gun = g[0][:, 2]
        event = g[0][:, 3]
        store("prior", g[0][:, 4:])
        m = enemy[te]
        anchor = w["anchor"][te]
        peers = m & ~anchor
        weights = np.where(anchor, g[0][:, 4, None], peers * g[0][:, 5, None] / peers.sum(1, keepdims=True).clip(1))
        norm = weights / weights.sum(1, keepdims=True).clip(1e-12)
        store("renorm", event[:, None] * norm)
        use = tr & hit
        model = choice(b[use], y[use], enemy[use], 18)
        raw = b[te]
        p = model(raw, m)
        store("choice", event[:, None] * p)
        use = tr & fired
        multi = choice(b[use], y[use], enemy[use], 18, noise[use])
        joint = multi(raw, m, noise[te])
        store("joint", gun[:, None] * joint)
        store("cross", p * (gun * joint.sum(1))[:, None])
        x, standard = transform(barrel, use)
        accuracy = expit(standard(barrel[te]) @ logistic(x, hit[use], penalty=64))
        store("track", p * (gun * accuracy)[:, None])
        if wide:
            store("off_clock", g[1][:, 3, None] * p)
            store("stale", event[:, None] * model(w["stale"][te], m))
            store("wrong", event[:, None] * model(wrong[pos], m))
            use = tr & hit
            blind = choice(b[use, :, :-2], y[use], enemy[use], 18)
            store("blind", event[:, None] * blind(raw[:, :, :-2], m))
            store("uniform", event[:, None] * m / m.sum(1, keepdims=True))
            nearest = softmax(np.where(m, -2 * np.log1p(w["aim"][te] / 3), -np.inf), axis=1)
            store("aim", event[:, None] * nearest)
        # Fit the conditional lethality stage on factual first recipients.
        sel = tr[:, None] & (y > 0)
        x = hp[sel]
        h, standard = transform(x, np.arange(len(x)))
        kill = logistic(h, w["death"][sel], penalty=40)
        store("lethal", expit(standard(hp[te].reshape(-1, hp.shape[-1])) @ kill).reshape(-1, 10))
    assert np.isfinite(trade[np.unique(own)]).all()
    for key, value in stored.items():
        assert np.isfinite(value).all() and value.min() >= 0 and value.max() <= 1
        if key not in ("prior", "lethal"):
            assert not ((value > 0) & ~enemy[q]).any() and (value.sum(1) <= 1 + 1e-8).all()
    return q, stored, trade


def rank(o, w, q, st):
    anchor = w["anchor"][q]
    killer = w["killer"][q]
    y = w["y"][q]
    active = y.sum(1) > 0
    death = w["death"][q]
    direct = st["prior"]

    def divide(p):
        return p / p.sum(1, keepdims=True).clip(1e-12)

    def reduce(x):
        primary = (x * anchor).sum(1)
        return np.c_[primary, x.sum(1) - primary, (x * killer).sum(1)]

    def brier(p, x):
        err = p - x
        return (err**2).sum(1) + (err.sum(1)) ** 2

    def named(p):
        top = p.argmax(1)
        exact = y[np.arange(len(y)), top]
        return np.c_[brier(p, y), -(y * np.log(p.clip(1e-9))).sum(1), 1 - exact, (reduce(p) - reduce(y)) ** 2]

    def prospective(p):
        return np.c_[
            brier(p, y), (p.sum(1) - y.sum(1)) ** 2, (reduce(p) - reduce(y)) ** 2, brier(st["lethal"] * p, death * 1.0)
        ]

    banks = {k: p for k, p in st.items() if k not in ("prior", "lethal")}
    conditional = {k: named(divide(p)) for k, p in banks.items() if k not in ("off_clock", "cross", "track")}
    all_scores = {k: prospective(p) for k, p in banks.items()}
    # Prior estimated any recipient for each label, not necessarily the first.
    any_event = o["y"][q, 2:] <= 16
    prior_mse = (direct - any_event) ** 2
    marginal = {k: (reduce(p)[:, :2] - any_event) ** 2 for k, p in banks.items()}
    marginal["prior"] = prior_mse
    return active, conditional, all_scores, marginal


def resolve(z, v, o, w, q, st, trade):
    # R, H or K dies to a shooter outside the trio. K may
    # also die to R, from the fitted R-to-K risk.
    ix = o["row"][q] - o["n"]
    friendly = o["friendly"][q]
    killer = w["killer"][q]
    anchor = w["anchor"][q]

    def switch(p):
        hit = (p * anchor).sum(1)
        loss = (p * killer).sum(1)
        s = np.zeros((len(z["r"]), 3))
        np.add.at(s, ix, np.c_[hit * friendly, hit * ~friendly, loss])
        return s / s.sum(1, keepdims=True).clip(1)

    truth = switch(w["death"][q] * 1.0)
    r = w["k_loss"][o["n"] :]
    truth = np.c_[truth, truth[:, 1] + truth[:, 2], truth[:, 2] + r]
    valid = z["trio"] & z["paired"]
    np.testing.assert_array_equal(truth[valid][:, [0, 1, 4]], v["y"][valid][:, [2, 4, 5], 2] <= 16)
    rates = {}
    for name, p in st.items():
        if name not in ("prior", "lethal"):
            s = switch(st["lethal"] * p)
            rates[name] = np.c_[s, s[:, 1] + s[:, 2], (s[:, 2] + trade[:, 1]).clip(0, 1)]
    return truth, rates


def first(z, idx, score=None):
    if score is None:
        score = np.zeros(len(z["r"]))
    order = idx[np.lexsort((-score[idx], z["t"][idx], z["r"][idx]))]
    return order[np.unique(z["r"][order], return_index=True)[1]]


def alarms(rows, z, o, w, q, st):
    ix = o["row"][q] - o["n"]
    # For each reading, report the most likely actor and recipient pair.
    possible = np.unique(ix)
    y = w["y"][q]
    for design in ("choice", "joint", "track"):
        p = st[design]
        best = np.full(len(z["r"]), -1.0)
        top = p.max(1)
        np.maximum.at(best, ix, top)
        winner = np.full(len(best), len(q))
        a = np.flatnonzero(top == best[ix])
        np.minimum.at(winner, ix[a], a)
        for threshold in (0.25, 0.5):
            idx = first(z, np.flatnonzero(best >= threshold), best)
            if not len(idx):
                continue
            who = winner[idx]
            to = p[who].argmax(1)
            ok = y[who, to] > 0
            lag = o["y"][q[who], 1]
            rows.append(
                dict(
                    panel="alarm",
                    scope="first_crossing",
                    split="strict",
                    design=design,
                    endpoint="pair",
                    n=len(idx),
                    one=best[idx].mean(),
                    two=ok.mean(),
                    threshold=threshold,
                    hits=ok.sum(),
                    rounds=len(first(z, possible)),
                    median_s=np.median(lag[ok]) / 64 if ok.any() else np.nan,
                )
            )
            if threshold > 0.25:
                continue
            print("alarm", design, len(idx), ok.sum(), flush=True)
            for sel in (ok, ~ok, (y[who].sum(1) > 0) & ~ok, ok & w["killer"][q[who], to]):
                if not sel.any():
                    continue
                j = np.argmax(sel * best[idx])
                i = idx[j]
                r = who[j]
                f = z["frame"].iloc[i]
                print(
                    design,
                    "example",
                    f.series,
                    f.demo,
                    f["round"],
                    z["t"][i],
                    "K H R",
                    *(slot(z[k][i]) for k in ("k", "h", "target")),
                    "from",
                    slot(o["actor"][q[r]]),
                    "to",
                    slot(to[j]),
                    round(best[i], 4),
                    "factual",
                    [(slot(s), int(lag[j]), bool(w["death"][q[r], s])) for s in np.flatnonzero(y[r])],
                    "win",
                    z["win"][i],
                    flush=True,
                )


def report(rows, z, v, o, w, split, q, st, trade):
    idx = o["row"][q] - o["n"]
    frame = z["frame"]
    cases = np.unique(idx)
    chief = first(z, cases)
    active, conditional, all_scores, marginal = rank(o, w, q, st)
    truth, rates = resolve(z, v, o, w, q, st, trade)
    primary = "choice"

    def delta(panel, subset, keys, models, ix):
        for name, val in models.items():
            if name == primary:
                continue
            for scope, sel in subset.items():
                if scope != "all" and name not in ("renorm", "joint", "prior", "track"):
                    continue
                summarize(
                    rows,
                    frame.iloc[ix[sel]],
                    panel,
                    split,
                    scope,
                    name + "_vs_choice",
                    keys,
                    val[sel],
                    models[primary][sel],
                )

    every = np.ones(len(q), bool)
    subset = dict(all=every, first=np.isin(idx, chief))
    conditional_subset = dict(all=active, first=active & subset["first"], multiple=active & (w["enemy"][q].sum(1) > 1))
    delta("recipient", conditional_subset, ["brier", "log", "top_error", "anchor", "elsewhere", "K"], conditional, idx)
    delta("forecast", subset, ["brier", "damage", "anchor", "elsewhere", "K", "kill"], all_scores, idx)
    delta(
        "any_hit", dict(all=every), ["anchor", "elsewhere"], {k: marginal[k] for k in ("prior", "choice", "joint")}, idx
    )
    identity = np.arange(len(frame))
    names = ["outside_R", "outside_H", "outside_K", "outside_HK", "K_traded"]
    delta("deaths", dict(all=cases, first=chief), names, {k: (truth - p) ** 2 for k, p in rates.items()}, identity)
    for scope, s in (("all", cases), ("first", chief)):
        summarize(
            rows,
            frame.iloc[s],
            "deaths",
            split,
            scope,
            "aggregate_vs_choice",
            ["K_traded"],
            (trade[s, :1] - truth[s, 4:]) ** 2,
            (rates[primary][s, 4:] - truth[s, 4:]) ** 2,
        )
    if split != "strict":
        return
    for name in ("choice", "joint", "renorm", "track"):
        summarize(rows, frame.iloc[cases], "cal_deaths", split, "all", name, names, rates[name][cases], truth[cases])
        p = st[name]
        a = p[active]
        a = a / a.sum(1, keepdims=True)
        y = w["y"][q][active]
        top = a.argmax(1)
        k = w["killer"][q][active]
        anchor = w["anchor"][q][active]

        def chosen(v, top=top, anchor=anchor, k=k):
            return np.c_[v[np.arange(len(v)), top], (v * anchor).sum(1), (v * k).sum(1)]

        summarize(
            rows,
            frame.iloc[idx[active]],
            "cal_named",
            split,
            "conditional",
            name,
            ["top", "anchor", "K"],
            chosen(a),
            chosen(y),
        )

        def metrics(v):
            return np.c_[v.sum(1), (v * w["anchor"][q]).sum(1), (v * w["killer"][q]).sum(1)]

        summarize(
            rows,
            frame.iloc[idx],
            "cal_forecast",
            split,
            "all",
            name,
            ["damage", "anchor", "K"],
            metrics(p),
            metrics(w["y"][q]),
        )
    print(
        "trade and counts",
        truth[cases].sum(0),
        len(chief),
        "prior conflicts",
        np.sum(st["prior"].max(1) > st["choice"].sum(1) + 1e-8),
        flush=True,
    )
    alarms(rows, z, o, w, q, st)


def main():
    d, z, r, v, o, w = setup()
    rows = []
    for split, cv in clocks(d, z, r):
        q, st, trade = fit(z, v, o, w, cv, split == "strict")
        report(rows, z, v, o, w, split, q, st, trade)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "augitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

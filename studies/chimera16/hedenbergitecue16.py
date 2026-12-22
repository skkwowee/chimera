"""Hedenbergite. Can an outside shooter recover from a miss?

Development-only spectator analysis of Diopside. Start with a firearm
kill by K followed by K's teammate H wounding R. Find the first gun
report by each other living player with no opposing firearm damage
by that actor on that tick. Only the first report after H's wound
is eligible. Call it a miss, with no claim about its intended target.
Issue a new forecast at the END of that report tick if H, K and R
are still alive and time remains on the scheduled clock. End at the
first trio death inclusive, H wound +16 ticks, K kill +128 ticks or
round end, whichever comes first. No use of realized remaining lifetime.
Retry means another gun report by this actor. Damage means their first
opposing firearm damage after the miss. All scored damage follows or
coincides with a retry. Only the later interval counts. One observation
per shooter per trio. Observations and horizons can overlap.

Initial conditions Diopside's original probabilities on first-shot miss.
Refresh also updates to the observed delay bin (+1..4, +5..8, +9..16).
Bin uses training frequencies at that same delay. These three use the
original training population including misses at the end of the clock.
Pulse learns a discrete per-tick logistic retry hazard and a second
logistic fit for later damage given retry. At-risk ticks continue to the
scheduled bound or retry. If a death or round end prevents a retry, count
the remaining ticks as no retry. Source injuries have up to 16 ticks.
Omit two source observations with shooter death on the first shot.
Clock uses empirical training hazards times the overall frequency of
damage conditional on retry. Single fits one logistic retry probability
from the same cues with explicit remaining-time thresholds.

Source and scoring folds follow Diopside. Recompute HP and shot history
through the missed shot. Update poses from the last known Refuge anchor
and use the impact -1 sample if newer. Keep existing impact line
estimates. Target stability means the same living opponent was nearest
by view angle at both readings, restricted to those alive at the second
reading. This does not measure perception or intention. Borrow replaces
prior shots with the nearest living teammate's where available. Wrong
substitutes that teammate's current heading. Stale retains the impact
pose. No_history omits actor burst features from the new hazard and hit
models. Late reflects the remaining time about 8 ticks.

Current allocates later damage across living opponents using a masked
conditional logit fit on training recoveries. Impact applies Augite's
broader model using the original poses and updated roster. Named loss
for comparing retry models holds Impact fixed. Cal_named is conditional
on later damage. Named alerts and replay examples instead use Current.
Round pricing fits the actor-side win chance on health and inventory
with retry and damage flags in training, integrating over the new
forecasts. Resources omits the flags. Direct uses all cues. Oracle is
a hindsight diagnostic. No causal interpretation.

Strict omits teams, event and map. Teams allows map. Maps excludes map
only. First retains the earliest eligible first miss per round. Six
requires six ticks left on the scheduled clock. Series intervals resample
10,000 times with forecasts fixed. Positive loss differences favor the
second method. Alarms take the highest probability on the first crossing
tick of each round. Median lead is seconds on hits. Selected examples.
"""

import numpy as np
import pandas as pd
from diopsidecue16 import (
    OUT,
    assemble,
    build,
    choice,
    clocks,
    data,
    expit,
    history,
    inventory,
    learn,
    logistic,
    observations,
    pool,
    position,
    slot,
    stage,
    summarize,
    transform,
    window,
)


def recent(r, t, x, delay):
    # Source itself must have been known by the shot. Never condition
    # on a later anchor merely because its earlier view is available.
    with np.load(OUT / "refugegrid-local.npz") as b:
        source = b["r"] * 10**7 + b["tick"]
        ref = r * 10**7 + t
        i = np.searchsorted(source, ref, side="right") - 1
        elapsed = ref - source[i]
        off = b["off"]
        j = np.searchsorted(off, elapsed, side="right") - 1
        lag = elapsed - off[j]
        ok = (i >= 0) & (j >= 0) & (elapsed <= 320) & (lag <= 10)
        assert np.all((b["r"][i[ok]] == r[ok]) & (lag[ok] >= 0))
        sample = b["x"]
        cur = np.zeros((len(t), 10, sample.shape[3]), "f")
        cur[ok] = sample[i[ok], j[ok]]
    swap = ~ok | (lag > delay)
    cur[swap, :, :6] = x[swap, 0]
    lag[swap] = delay[swap] + 1
    return cur, lag, ok


def misses(d, z, e, o, w, b):
    r, t, h, p, x, sev = pool(d, e)
    k, hp, _, _, _, _, _ = history(e, r, t, h, p, x, sev)
    n = o["n"]
    m = np.flatnonzero(b["labels"][:, 0] & ~b["labels"][:, 1])
    a = o["row"][m]
    f = np.r_[np.arange(n), z["index"]][a]
    k = np.r_[k, z["k"]][a]
    r, t, h, p, x, hp = (v[f] for v in (r, t, h, p, x, hp))
    actor = o["actor"][m]
    idx = np.arange(len(m))
    delay = o["y"][m, 0]
    now = t + delay
    left = np.minimum(16, o["limit"][m]) - delay
    poses, lag, equip = recent(r, now, x, delay)
    i, events = window(e, r, now - 64, 64)
    _, tick, src, dst, g, kind, amount = events.T
    age = now[i] - tick
    fresh = tick > t[i]
    dmg = (kind == 0) & (amount > 0) & (dst >= 0)
    dead = (kind == 1) & (dst >= 0) & fresh
    kill = dead & ((dst == k[i]) | (dst == h[i]) | (dst == p[i]))
    resolved = np.bincount(i[kill], minlength=len(m)) > 0
    actor_dead = np.bincount(i[dead & (dst == actor[i])], minlength=len(m)) > 0
    hurt = dmg & fresh
    np.add.at(hp, (i[hurt], dst[hurt]), -amount[hurt])
    hp[i[dead], dst[dead]] = 0
    hp = hp.clip(0, 100)
    gun = (g == 1) & (kind == 2) & (src >= 0)
    history64 = np.zeros((len(m), 10, 64), bool)
    history64[i[gun], src[gun], age[gun]] = True
    assert history64[idx, actor, 0].all()
    miss = dmg & (src == actor[i]) & (src // 5 != dst // 5) & (g == 1) & fresh
    assert not miss.any()
    available = (left > 0) & ~resolved
    scored = a >= n
    q = np.flatnonzero(scored & available)
    held = a[q] - n
    assert (z["lead"][held] > delay[q]).all()
    tv = b["labels"][m, 2:] * 1.0
    i2, u = window(e, r, now, left)
    _, tick2, who, target, gun2, kind2, _ = u.T
    follow = tick2 - now[i2]
    end = (kind2 == 1) & ((target == k[i2]) | (target == h[i2]) | (target == p[i2]))
    stop = np.full(len(m), 999)
    np.minimum.at(stop, i2[end], follow[end])
    again = (kind2 == 2) & (gun2 == 1) & (who == actor[i2]) & (follow <= stop[i2]) & available[i2]
    retry = np.full(len(m), 999)
    np.minimum.at(retry, i2[again], follow[again])
    np.testing.assert_array_equal(retry <= 16, tv[:, 0])
    np.testing.assert_array_equal(w["y"][m].sum(1), tv[:, 1])
    candidates = w["enemy"][m] & (hp > 0)
    # A source immediately resolved at this tick can have nobody alive opposite.
    candidates[~available] = w["enemy"][m][~available]
    assert not ((w["y"][m] > 0) & ~candidates).any()
    source = ~scored & available
    print(
        "first miss",
        len(m),
        scored.sum(),
        "open",
        source.sum(),
        len(q),
        "actor losses",
        actor_dead[source].sum(),
        actor_dead[q].sum(),
        "held outcomes",
        tv[q].sum(0),
        flush=True,
    )
    print(
        "retry lag",
        [(len(v), np.bincount(retry[v], minlength=17)[:17]) for v in (np.where(source)[0], q)],
        "pose",
        np.unique(lag[q], return_counts=True),
        flush=True,
    )
    return dict(
        m=m,
        a=a,
        q=q,
        n=n,
        r=r,
        t=t,
        h=h,
        p=p,
        k=k,
        x=x,
        actor=actor,
        now=now,
        delay=delay,
        left=left,
        poses=poses,
        lag=lag,
        equip=equip,
        dead=actor_dead,
        hp=hp,
        history=history64,
        available=available,
        out=tv,
        retry=retry,
        candidates=candidates,
        truth=w["y"][m],
        win=d.win.to_numpy()[r] == (actor < 5),
    )


def setup():
    d, e, z, r, y, bank = assemble()
    v = observations(d, e, z, bank)
    o = data(d, e, z, bank, v)
    w = inventory(d, e, z, o)
    b = build(d, z, e, o, w)
    s = misses(d, z, e, o, w, b)
    return d, z, r, o, w, b, s


def design(z, o, w, b, s):
    m = s["m"]
    u = s["actor"]
    old = s["x"][:, 0]
    cur = s["poses"]
    n = len(u)
    j = np.arange(n)
    allies = np.arange(10)[None, :] // 5 == u[:, None] // 5
    hp = s["hp"]
    live = hp > 0
    peer = allies & live & (np.arange(10)[None, :] != u[:, None])
    span = np.linalg.norm(cur[:, :, :3] - cur[j, u, None, :3], axis=2)
    ally = np.where(peer.any(1), np.where(peer, span, np.inf).argmin(1), u)
    enemy = s["candidates"]
    emitted = s["history"]
    health = hp / 100
    current = cur[j, u]
    seq = emitted[j, u]
    lag = s["lag"]
    old_view = w["bank"][m]
    aim0 = w["aim"][m]
    prior = np.where(enemy, aim0, np.inf).argmin(1)
    lined = o["lanes"][m]
    side = o["friendly"][m]
    age = np.where(emitted, np.arange(64), 999).min(2)

    def burst(hist):
        last, gap = np.sort(np.where(hist[:, 1:], np.arange(1, 64), 999), axis=1)[:, :2].T
        rem = np.exp(-last / 9)
        regular = (last <= 10) & (gap - last <= 10)
        return np.c_[
            rem,
            last <= 8,
            regular,
            last <= 5,
            (last == 6),
            (last == 7),
            regular & (last == gap - last),
            hist[:, 1:17].sum(1),
            hist[:, 1:33].sum(1),
        ]

    rhythm = burst(seq)
    alternate = burst(emitted[j, ally])

    def view(form):
        pose = old if form == "old" else cur
        x, v = position(pose[:, None], 0)
        head = ally if form == "peer" else u
        vec = x - x[j, u, None, :]
        vec[:, :, 2] -= 16
        dist = np.linalg.norm(vec, axis=2).clip(1)
        angle = np.rad2deg(np.arccos(((vec * v[j, head, None, :]).sum(2) / dist).clip(-1, 1)))
        incoming = np.rad2deg(np.arccos(((-vec * v).sum(2) / dist).clip(-1, 1)))
        narrow = np.exp(-angle / 4)
        focus = np.exp(-angle / 10)
        threat = np.exp(-incoming / 9)
        close = np.exp(-dist / 850)
        shooting = np.exp(-age / 10)
        prior_view = np.exp(-aim0 / 9)
        # Mask movements by the elapsed time since the impact pose.
        delta = (s["delay"] + 1 - lag).clip(1)
        speed = np.linalg.norm(x - old[:, :, :3], axis=2) / delta[:, None]
        front = np.where(enemy, angle, np.inf).argmin(1)
        locked = front == prior
        v0 = np.stack(
            [
                narrow,
                focus,
                np.exp(-angle / 24),
                threat,
                close,
                threat * shooting,
                shooting,
                lined * focus,
                prior_view,
                prior_view * focus,
                old_view[:, :, 10],
                old_view[:, :, 11],
                speed / 4,
                health,
            ],
            axis=2,
        )
        main = v0[j, front]
        valid = v0 * enemy[:, :, None]
        h = np.c_[
            main, valid.max(1)[:, [3, 5, 6, 7]], locked, locked * main[:, 1], speed[j, u] / 4, main[:, 1] * rhythm[:, 0]
        ]
        return h, v0, front

    focus, pair, front = view("now")
    prior_focus, _, _ = view("old")
    other, other_pair, _ = view("peer")
    resources = np.c_[
        side,
        u < 5,
        health[j, u],
        current[:, 7] / 4500,
        current[:, 8] <= 2,
        current[:, 8].clip(0, 30) / 30,
        current[:, 9],
        current[:, 10],
        current[:, 11],
        current[:, 14] > 0,
        s["equip"],
        lag / 10,
        s["delay"] / 16,
    ]
    team = []
    for mask in (allies, ~allies):
        team.extend([(mask & live).sum(1), (health * mask).sum(1), (cur[:, :, 7] * mask * live).sum(1) / 4500])
    core = np.c_[
        resources[:, [0, 1, 2, 3]],
        np.column_stack(team),
        health[j, s["h"]],
        health[j, s["p"]],
        health[j, s["k"]],
        cur[j, u, 13],
    ]
    common = np.c_[resources, core[:, 4:]]
    full = np.c_[common, focus, rhythm]
    changed = focus.copy()
    changed[:, -1] = focus[:, 1] * alternate[:, 0]
    mute = np.c_[common, focus[:, :-1]]
    alt = dict(
        wrong=np.c_[common, other, rhythm],
        stale=np.c_[common, prior_focus, rhythm],
        borrow=np.c_[common, changed, alternate],
    )
    x = s["q"]
    print(
        "top stable",
        np.sum(front[x] == prior[x]),
        "changed pose",
        np.sum(lag[x] < s["delay"][x] + 1),
        "ties",
        np.sum(s["truth"][x] > 0),
        flush=True,
    )
    return dict(
        full=full, mute=mute, controls=alt, core=core, front=front, prior=prior, pair=pair, other_pair=other_pair
    )


def passage(s):
    # Each tick the firearm remains unfired is a new at-risk interval.
    i, step = np.where(np.arange(1, 16) <= np.minimum(s["left"], s["retry"])[:, None])
    tick = step + 1
    event = s["retry"][i] == tick
    assert event.sum() == s["out"][:, 0].sum()
    return i, step, event


def hazard(x, s, tr, exposure):
    # Training does not condition on any subsequent trio death.
    i, step, event = exposure
    use = tr[i]
    calendar = np.eye(15)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] * 4.0
    a, standard = transform(x, tr)
    mat = np.c_[standard(x[i[use]]), calendar[step[use]]]
    coef = logistic(mat, event[use], penalty=75)
    intercept = calendar @ coef[a.shape[1] :]

    def apply(v, room):
        risk = expit((standard(v) @ coef[: a.shape[1]])[:, None] + intercept[None, :])
        open_ = np.arange(1, 16) <= room[:, None]
        return 1 - np.prod(1 - risk * open_, axis=1)

    return apply


def provisional(o, w, b, s, train, positions):
    # Preserve Diopside's original broader training frame, including
    # reports already on the last tick. Integrate or update delay.
    all_a = o["row"]
    tr = train[all_a] & (all_a < o["n"])
    use = tr & b["labels"][:, 0]
    shot = s["m"][positions]
    raw = learn(o["bank"], o["y"], tr, shot, o["limit"])[0]
    route = np.diff(raw[:, :3], axis=1, prepend=0.0) / raw[:, 2, None]
    observed = np.eye(3)[np.searchsorted([4, 8, 16], s["delay"][positions])]
    x, scale = transform(b["full"], use)
    y = b["labels"][use]
    lag = np.searchsorted([4, 8, 16], o["y"][use, 0])
    estimates = {}
    for key, branches in (("initial", route), ("refresh", observed)):
        pred = stage(x, y, lag, {"query": scale(b["full"][shot])}, branches, o["limit"][shot], None)["query"]
        estimates[key] = pred[:, 1:3] / (1 - pred[:, :1]).clip(1e-12)
    means = np.array([y[~y[:, 1] & (lag == j), 2:].mean(0) for j in range(3)])
    estimates["bin"] = observed @ means
    source = tr & (o["y"][:, 1] <= 16)
    candidate = choice(w["bank"][source], w["y"][source], w["enemy"][source], 18)
    prior = candidate(w["bank"][shot], s["candidates"][positions])
    return estimates, prior


def outcomes(s, F, tr, te, rates):
    # Price a retry with or without damage to any opposing player.
    x = s["out"]
    even = F["core"]
    a, std = transform(even, tr)
    test = std(even[te])
    goal = s["win"][tr]
    rate = expit(test @ logistic(a, goal, penalty=60))
    mat = np.c_[a, x[tr] * 4.0]
    coef = logistic(mat, goal, penalty=60)
    price = expit((test @ coef[:-2])[:, None] + 4 * np.array([0.0, coef[-2], coef[-2:].sum()]))

    def value(p):
        return np.c_[1 - p[:, 0], p[:, 0] - p[:, 1], p[:, 1]]

    def apply(p):
        return (value(p) * price).sum(1)

    prices = {name: apply(v) for name, v in rates.items() if name in ("refresh", "pulse", "clock")}
    prices["oracle"] = apply(x[te])
    prices["resources"] = rate
    a, std = transform(F["full"], tr)
    prices["direct"] = expit(std(F["full"][te]) @ logistic(a, goal, penalty=110))
    return prices


def fit(o, w, b, s, F, cv, wide):
    n = s["n"]
    a = s["a"]
    q = s["q"]
    x = s["out"]
    enemy = s["candidates"]
    exposure = passage(s)
    forecasts = {}
    direct = {}
    shares = {}

    def record(bank, name, ix, v):
        bank.setdefault(name, np.full((len(q), *v.shape[1:]), np.nan))[ix] = v

    for train, test in zip(*cv, strict=True):
        tr = train[a] & (a < n) & s["available"] & ~s["dead"]
        held = test[a[q]]
        te = q[held]
        if not len(te):
            continue
        rates, prior = provisional(o, w, b, s, train, te)
        # Training rate at each remaining exposure from the discrete hazard.
        i, step, event = exposure
        use = tr[i]
        count = np.bincount(step[use], minlength=15)
        pos = np.bincount(step[use & event], minlength=15)
        cumulative = 1 - np.cumprod(1 - pos / count.clip(1))
        once = tr & (x[:, 0] > 0)
        room = s["left"][te]
        clock = cumulative[room - 1]
        rates["clock"] = np.c_[clock, clock * x[once, 1].mean()]
        # A direct single-reading logistic fit sees the same features
        # and nonlinear remaining-time thresholds at the new clock.
        single = np.c_[F["full"], s["left"][:, None] >= np.arange(4, 12)]
        x0, st = transform(single, tr)
        fire = expit(st(single[te]) @ logistic(x0, x[tr, 0], penalty=75))
        x1, st = transform(single, once)
        conditional = expit(st(single[te]) @ logistic(x1, x[once, 1], penalty=90))
        rates["single"] = np.c_[fire, fire * conditional]
        for label, key in (("full", "pulse"), ("mute", "no_history")):
            if label != "full" and not wide:
                continue
            bank = F[label]
            apply = hazard(bank, s, tr, exposure)
            z, scale = transform(bank, once)
            hit = logistic(z, x[once, 1], penalty=90)
            forms = {key: bank}
            if label == "full" and wide:
                forms.update(F["controls"])
            for name, v in forms.items():
                retry = apply(v[te], room)
                hurt = expit(scale(v[te]) @ hit)
                rates[name] = np.c_[retry, retry * hurt]
                if name == "pulse" and wide:
                    late = apply(v[te], (16 - room).clip(1, 15))
                    rates["late"] = np.c_[late, late * hurt]
        for name, value in rates.items():
            record(forecasts, name, held, value)
        for name, value in outcomes(s, F, tr, te, rates).items():
            record(direct, name, held, value)
        # Conditional on a conversion, which rival was first hurt?
        good = tr & (x[:, 1] > 0)
        fitted = choice(F["pair"][good], s["truth"][good], enemy[good], 14.0)
        for name, value in (("current", F["pair"]), ("wrong", F["other_pair"])):
            record(shares, name, held, fitted(value[te], enemy[te]))
        record(shares, "impact", held, prior)
    for v in [*forecasts.values(), *direct.values(), *shares.values()]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    assert all((v[:, 0] >= v[:, 1]).all() for v in forecasts.values())
    assert all(np.allclose(v.sum(1), 1) for v in shares.values())
    return forecasts, shares, direct


def crossing(s, index, score):
    q = s["q"]
    a = q[index]
    order = index[np.lexsort((-score[index], s["now"][a], s["r"][a]))]
    return order[np.unique(s["r"][q[order]], return_index=True)[1]]


def alarms(rows, z, o, s, F, rates, shares):
    q = s["q"]
    frame = z["frame"].iloc[s["a"][q] - s["n"]]
    rounds = len(np.unique(s["r"][q]))
    y = s["out"][q]
    actual = s["truth"][q]
    winner = shares["current"].argmax(1)
    named = actual[np.arange(len(q)), winner] > 0
    late = o["y"][s["m"][q], 1] - s["delay"][q]
    for model in ("clock", "refresh", "pulse"):
        u = rates[model]
        for endpoint, p, goal, cut, lead in (
            ("retry", u[:, 0], y[:, 0] > 0, 0.65, s["retry"][q]),
            ("wound", u[:, 1], y[:, 1] > 0, 0.18, late),
            ("named", u[:, 1] * shares["current"].max(1), named, 0.18, late),
        ):
            idx = crossing(s, np.flatnonzero(p >= cut), p)
            if not len(idx):
                continue
            ok = goal[idx]
            rows.append(
                dict(
                    panel="alert",
                    split="strict",
                    scope="round",
                    design=model,
                    endpoint=endpoint,
                    n=len(idx),
                    one=p[idx].mean(),
                    two=ok.mean(),
                    threshold=cut,
                    hits=ok.sum(),
                    rounds=rounds,
                    median_s=np.median(lead[idx[ok]]) / 64 if ok.any() else np.nan,
                )
            )
            if model != "pulse" or endpoint != "named":
                continue
            for sel in (ok, ~ok & (y[idx, 0] > 0), y[idx, 0] == 0, ok & (F["front"][q[idx]] != F["prior"][q[idx]])):
                if not sel.any():
                    continue
                i = idx[np.argmax(p[idx] * sel)]
                j = q[i]
                f = frame.iloc[i]
                print(
                    "example",
                    f.series,
                    f.demo,
                    f["round"],
                    s["t"][j],
                    s["now"][j],
                    "K H R",
                    *(slot(s[k][j]) for k in ("k", "h", "p")),
                    "actor pre current forecast",
                    slot(s["actor"][j]),
                    slot(F["prior"][j]),
                    slot(F["front"][j]),
                    slot(winner[i]),
                    "p repeat hit named",
                    np.round([*u[i], p[i]], 4),
                    "observed",
                    s["retry"][j],
                    [(slot(a), int(late[i])) for a in np.flatnonzero(actual[i])],
                    "win",
                    s["win"][j],
                    flush=True,
                )


def report(rows, z, o, s, F, split, rates, shares, prices):
    q = s["q"]
    frame = z["frame"].iloc[s["a"][q] - s["n"]]
    all0 = np.arange(len(q))
    scopes = {"all": all0, "first": crossing(s, all0, np.zeros(len(q))), "six": np.flatnonzero(s["left"][q] >= 6)}
    x = s["out"][q]
    y = s["truth"][q]
    win = s["win"][q] * 1.0
    hit = x[:, 1] > 0

    def loss(p):
        def classes(v):
            return np.c_[1 - v[:, 0], v[:, 0] - v[:, 1], v[:, 1]]

        names = p[:, 1, None] * shares["impact"]
        err = (p - x) ** 2
        return np.c_[err, ((classes(p) - classes(x)) ** 2).sum(1), ((names - y) ** 2).sum(1) + err[:, 1]]

    def named(p):
        u = p[hit]
        t = y[hit]
        return np.c_[
            ((u - t) ** 2).sum(1), -np.sum(t * np.log(u.clip(1e-9)), axis=1), 1.0 - t[np.arange(len(t)), u.argmax(1)]
        ]

    keys = ["retry", "damage", "joint", "named"]
    scores = {name: loss(v) for name, v in rates.items()}
    for scope, idx in scopes.items():
        for key, val in scores.items():
            if key == "pulse" or (scope != "all" and key not in ("single", "refresh", "bin", "clock")):
                continue
            summarize(
                rows, frame.iloc[idx], "forecast", split, scope, key + "_vs_pulse", keys, val[idx], scores["pulse"][idx]
            )
        for key in ("initial", "bin"):
            summarize(
                rows,
                frame.iloc[idx],
                "update",
                split,
                scope,
                key + "_vs_refresh",
                keys,
                scores[key][idx],
                scores["refresh"][idx],
            )
        if scope != "six":
            for key, v in prices.items():
                if key == "pulse":
                    continue
                summarize(
                    rows,
                    frame.iloc[idx],
                    "win",
                    split,
                    scope,
                    key + "_vs_pulse",
                    ["actor_side"],
                    ((win - v) ** 2)[idx, None],
                    ((win - prices["pulse"]) ** 2)[idx, None],
                )
    for key in ("impact", "wrong"):
        summarize(
            rows,
            frame.iloc[np.where(hit)[0]],
            "recipient",
            split,
            "given_hit",
            key + "_vs_current",
            ["brier", "log", "error"],
            named(shares[key]),
            named(shares["current"]),
        )
    if split != "strict":
        return
    stable = F["front"][q] == F["prior"][q]

    def group(a):
        return np.c_[rates["pulse"][a], rates["refresh"][a], prices["pulse"][a]]

    for key, idx in dict(**scopes, stable=np.where(stable)[0], changed=np.where(~stable)[0]).items():
        goal = np.c_[x[idx], x[idx], win[idx]]
        summarize(
            rows,
            frame.iloc[idx],
            "calibration",
            split,
            key,
            "pulse",
            ["retry", "damage", "refresh_retry", "refresh_damage", "price"],
            group(idx),
            goal,
        )
    # Matched observations and forecasted recipient identities.
    t = y[hit]
    target = t.argmax(1)
    first = F["prior"][q][hit]
    last = F["front"][q][hit]
    print(
        "counts",
        len(q),
        len(scopes["first"]),
        len(scopes["six"]),
        x.sum(0),
        int(stable.sum()),
        "on hit stable",
        np.sum(first == last),
        "nearest at impact, report",
        np.sum(first == target),
        np.sum(last == target),
        flush=True,
    )
    for key, p in shares.items():
        u = p[hit]
        top = u.argmax(1)
        summarize(
            rows,
            frame.iloc[np.where(hit)[0]],
            "cal_named",
            split,
            "given_hit",
            key,
            ["top"],
            u.max(1, keepdims=True),
            t[np.arange(len(t)), top, None],
        )
    alarms(rows, z, o, s, F, rates, shares)


def main():
    d, z, r, o, w, b, s = setup()
    forms = design(z, o, w, b, s)
    rows = []
    for split, cv in clocks(d, z, r):
        rates, shares, prices = fit(o, w, b, s, forms, cv, split == "strict")
        report(rows, z, o, s, forms, split, rates, shares, prices)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "hedenbergitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

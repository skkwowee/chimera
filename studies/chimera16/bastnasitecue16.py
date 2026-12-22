"""Bastnasite. An alternative teammate can cover an external threat.
Who actually engages, and who is lost?

Spectator forecasts in development, using Piedmontite burst landmarks.
I has hit J. Keep I, J, at least two allies of I and at least one more
enemy alive at the read. Nominate one ally K and one rival L other
than J by strongest potential incoming L-to-K pressure. For M choose
the best other ally on I's side to cover L, excluding I and K. Rank
with positions at read plus frozen-velocity wall and smoke probes.
No filter on later activity, survival or actual engagement. Every
model uses these same candidates and all clocks, even weak nominees.
Other opponents N include J but exclude L.

Primary set before scoring. Predict the first opposing firearm damage
within 64 ticks on six directed links: L on K, K on L, M on L, L on M,
M on any N, any N on M, plus none. Multiple simultaneous directed
links count as none. All other players' actions can precede this
event. Compare Route to Present with strict held seven-state summed
Brier. Both know Allanite context, chosen participants, their current
and projected geometry against L, and M's current opportunities with
other opponents N. Route adds simultaneous projected M-N lines.

Read the action definitions in Allanite. Rays are estimated against
current smoke and walls with gaze frozen and 8/24 tick extrapolations.
Reverse flips M-N motion. Kinetic removes M-N projected ray checks.
Peer replaces M in the extra projected features with a rotating
other live teammate of K, keeping M when none available. Sound adds
anonymous gun and step emission bearings with same-type masking by
self or team. Prior shifts those eight ticks earlier. Other moves
only the listener. These approximations do not identify audible cues.

Separate is M-N first among the six links above. Late also needs
16 ticks until that hit and both next shots. Divert is M-N damage
before M damages L. Assist means M hits L before L hits K, Beaten
the opposite, Hit any L on K. For these races, only positive opposing
firearm hits within 64 ticks count. Safe adds K survival to Assist.
Deaths count to 128 ticks or round end. Lost means K died, Exposed
means M died. External requires L gunning down K. Trade requires
External then M killing L by gun and surviving. Save means M kills
L by gun while K survives. Costly combines Divert and Lost. Win
is I's side winning. Repeated clocks overlap.

Ridge read weights equal, penalty 48. Clip, normalize seven-way
output and separately predict binary events. Strict excludes teams,
event and map. Map and team/event refits overlap. Bootstrap whole
series at fixed predictions. Positive gain reduces Brier. Secondary
contrasts exploratory. Alert rows use earliest threshold crossing
per round, highest score breaks ties. Lead in seconds on hits. Named
gets N right by strongest aimed opportunity or threat, Directed
adds correct direction, Early counts hits with Late timing. Hidden
means no current M-N sight either way. For matched hidden contrasts
compare +24 openings vs blocked using stratum overlap weights,
resampling entire series. Expected is the blocked rate, Gain the
difference of rates. Example team slots one-based, delays in ticks,
999 for absent events.

This measures observable competition. Contact with N need not
represent a lost chance to defend K or a deliberate choice. Overlap
and outcome-dependent descriptions cannot establish causality.
"""

import numpy as np
import pandas as pd
from allanitecue16 import context, outcomes, traces
from competition16 import degrees
from epidotecue16 import norm
from garnetcue16 import stats
from history16 import OUT
from onyxcue16 import alerts
from peonycue16 import slot
from piedmontitecue16 import cohort, labels
from varisciteview16 import ridge


def nominate(t, trace, pos):
    team = t["ally"]
    use = team.sum(1) >= 2
    alive = t["live"]
    x = t["cur"]
    skill = 0.20 + 0.80 * ((x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] == 0))
    power = []
    for key in ["view", "ahead", "later"]:
        frame = pos[key]
        aim = np.exp(-degrees(frame) / 15)
        proximity = np.exp(-norm(frame[:, :, None, :3] - frame[:, None, :, :3]) / 700)
        power.append(0.8 * aim * trace[key] * skill[:, :, None] + 0.14 * aim + 0.06 * proximity)
    ability = np.maximum.reduce(power)
    allowed = t["helper"][:, :, None] & team[:, None, :]
    idx = np.flatnonzero(use)
    choice = np.where(allowed, ability, -1)[idx].reshape(len(idx), 100).argmax(1)
    l, k = choice // 10, choice % 10
    own = team[idx].copy()
    q = np.arange(len(idx))
    own[q, k] = False
    allies = np.where(own, ability[idx, :, l], -1)
    m = allies.argmax(1)
    peer = np.where(own, (np.arange(10) - m[:, None] - 1) % 10, 99).argmin(1)
    j = t["j"][idx]
    n = alive[idx] & (np.arange(10) // 5 == l[:, None] // 5) & (np.arange(10) != l[:, None])
    assert n[q, j].all()
    assert own[q, m].all()
    assert own[q, peer].all()
    assert ((k != m) & (k != t["i"][idx]) & (l != j)).all()
    order = np.full(team.shape, -1)
    order[t["rows"], t["k"]] = np.arange(len(t["k"]))
    row = order[idx, k]
    assert np.all(row >= 0)
    u = dict(
        idx=idx,
        row=row,
        k=k,
        l=l,
        m=m,
        peer=peer,
        n=n,
        j=j,
        q=q,
        i=t["i"][idx],
        skill=skill,
        threat=ability[idx, l, k],
        support=ability[idx, m, l],
        count=t["live"][idx].sum(1),
        frame=t["frame"].iloc[idx].reset_index(drop=True),
    )
    for key in ["r", "tick", "wound", "stop", "age", "win", "group"]:
        u[key] = t[key][idx]
    return u


def records(t, u):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 5] != 0) & (raw[:, 2] >= 0)]
    idx = u["idx"]
    lo, hi = np.searchsorted(raw[:, 0], [u["r"], u["r"] + 1])
    num = hi - lo
    g = np.repeat(u["q"], num)
    r = np.arange(len(g)) + (lo - num.cumsum() + num)[g]
    dt = raw[r, 1] - u["tick"][g]
    ok = (dt >= -15) & (dt <= 128)
    g, dt = g[ok], dt[ok]
    a, b, gun, kind = raw[r[ok], 2:6].T
    deadly = (kind == 1) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (dt > 0)
    kills = np.full((len(idx), 10, 10), 999, np.int16)
    np.minimum.at(kills, (g[deadly], a[deadly], b[deadly]), dt[deadly])
    steps = np.zeros((len(idx), 16, 10), bool)
    heard = (kind == 3) & (dt <= 0)
    steps[g[heard], 15 + dt[heard], a[heard]] = True
    u["steps"] = steps
    return kills


def events(t, u):
    idx = u["idx"]
    q, k, l, m, n = [u[key] for key in ["q", "k", "l", "m", "n"]]
    kills = records(t, u)
    when = t["when"][idx]
    out = np.where(n, when[q, m, :], 999)
    incoming = np.where(n, when[q, :, m], 999)
    role_time = np.c_[when[q, l, k], when[q, k, l], when[q, m, l], when[q, l, m], out, incoming]
    actor = role_time.argmin(1)
    lag = role_time[q, actor]
    distinct = (role_time == lag[:, None]).sum(1) == 1
    which = np.where(actor < 4, actor, np.where(actor < 14, 4, 5))
    who = np.where((actor >= 4) & distinct, (actor - 4) % 10, -1)
    role = np.where(distinct, which, 6)
    # First fire and first damage need not involve the same player.
    fire = t["fired"][idx]
    death = t["dead"][idx]
    other = who >= 0
    early = other & (np.minimum.reduce([lag, fire[q, m], fire[q, who]]) >= 16)
    sponsor = when[q, m, l]
    attack = when[q, l, k]
    competing = np.minimum(out.min(1), incoming.min(1))
    assist = (sponsor < attack) & (sponsor <= 64)
    danger = (attack < sponsor) & (attack <= 64)
    off = (competing < sponsor) & (competing <= 64)
    dead = death[q, k] <= 128
    lost = kills[q, l, k]
    reply = kills[q, m, l]
    safe = (reply <= 128) & (death[q, m] > 128)
    exchange = (lost < reply) & safe
    arrived = (reply <= 128) & ~dead
    u.update(
        role=role,
        who=who,
        lag=lag,
        fire=fire,
        death=death,
        assist=assist,
        lost=lost,
        reply=reply,
        off=off,
        dead=dead,
        other=other,
    )
    extra = dict(
        separate=other,
        late=early,
        divert=off,
        assist=assist,
        beaten=danger,
        safe=assist & ~dead,
        hit=attack <= 64,
        lost=dead,
        external=lost <= 128,
        double=dead & (death[q, m] <= 128),
        trade=exchange,
        save=arrived,
        costly=off & dead,
        exposed=death[q, m] <= 128,
        win=u["win"],
    )
    return np.c_[np.eye(7)[role], *list(extra.values())].astype(float), list(extra)


def hearing(t, u, listener):
    # Anonymous reports in four four-tick windows. Remove ticks of
    # the same estimated emission type by the listener or their team
    # within range. Positions are interpolated only toward the read.
    idx = u["idx"]
    x = t["cur"][idx]
    p = t["prev_pose"][idx]
    q = u["q"]
    l = u["l"]
    # Two eight-tick portions use their corresponding bounding poses.
    p1 = t["last_pose"][idx]
    alpha = np.arange(1, 9, dtype="f")[None, :, None, None] / 8
    parts = [a[:, None, :, :3] + (b[:, :, :3] - a[:, :, :3])[:, None] * alpha for a, b in [(p, p1), (p1, x)]]
    pose = np.concatenate(parts, axis=1)
    delta = pose - pose[q, :, listener][:, :, None]
    distance = norm(delta)
    beta = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    other = np.abs((beta - beta[q, :, l, None] + 180) % 360 - 180) > 35
    front = np.abs((beta - x[q, listener, None, None, 3] + 180) % 360 - 180) < 40
    side = np.arange(10) // 5 == listener[:, None] // 5

    def channel(raw, maximum):
        inside = raw & (distance < maximum)
        clean = inside & ~(inside & side[:, None, :]).any(2, keepdims=True)
        count = clean.any(2).reshape(len(q), 4, 4).any(2)
        away = (clean & other).any(2).reshape(len(q), 4, 4).any(2)
        on = (clean & other & front).any(2).reshape(len(q), 4, 4).any(2)

        def section(s):
            return np.c_[
                count[:, s], away[:, s], on[:, s], away[:, s].any(1) * u["support"], away[:, s].any(1) * u["threat"]
            ]

        return section(slice(2, 4)), section(slice(0, 2))

    gun, prior_gun = channel(t["recent"][idx], 2000)
    step, prior_step = channel(u["steps"], 1100)
    return gun, step, np.c_[prior_gun, prior_step]


def design(t, u, trace, pos, base):
    ix = u["idx"]
    q, k, l, m, n = [u[key] for key in ["q", "k", "l", "m", "n"]]
    core = context(t, trace, pos, base)["shared"][u["row"]]
    x = pos["view"][ix]
    health = x[:, :, 5] / 100
    amount = x[:, :, 7] / 4000
    skill = u["skill"][ix]
    hot = t["recent"][ix, 8:].any(1)
    twice = t["recent"][ix, 8:].sum(1) >= 2
    prior = t["recent"][ix, :8].any(1)
    labels = t["seen"][ix] >= -15
    speed = norm(x[:, :, :3] - pos["old"][ix, :, :3]).clip(max=32) / 32
    resource = []
    for a in [k, l, m]:
        resource.extend(
            [
                health[q, a],
                amount[q, a],
                hot[q, a],
                twice[q, a],
                prior[q, a],
                skill[q, a],
                speed[q, a],
                x[q, a, 6] / 100,
                x[q, a, 8].clip(0, 30) / 30,
                x[q, a, 9],
                x[q, a, 14].clip(0, 1),
            ]
        )
    for a, b in [(k, l), (m, l)]:
        resource.extend([labels[q, a, b], labels[q, b, a]])
    near = np.exp(-norm(x[q, k, :3] - x[q, m, :3]) / 700)
    resource.extend([near, u["support"], u["threat"], u["support"] * u["threat"]])
    aim = {key: np.exp(-degrees(p[ix]) / 12) for key, p in pos.items()}
    chosen = []
    for key in ["view", "ahead", "later"]:
        direct = aim[key]
        shoot = direct * trace[key][ix] * skill[:, :, None]
        for a, b in [(l, k), (k, l), (m, l), (l, m)]:
            chosen.extend([direct[q, a, b], shoot[q, a, b], shoot[q, a, b] * hot[q, a]])
        chosen.extend(
            [
                shoot[q, l, k] * shoot[q, m, l],
                shoot[q, l, k] * shoot[q, k, l],
                shoot[q, l, k] * shoot[q, l, m],
                shoot[q, m, l] * shoot[q, k, l],
            ]
        )
        if key == "later":
            u.update(danger=shoot[q, l, k], answer=shoot[q, k, l], cover=shoot[q, m, l], both=shoot[q, l, m])
    focus = np.c_[core, np.column_stack(resource + chosen)]

    def peak(z):
        return np.where(n, z, 0).max(1)

    def rival(key, a, blind=False):
        raw = aim[key]
        out = raw[q, a, :]
        inv = raw[q, :, a]
        wall = trace[key][ix]
        forward = wall[q, a, :] if not blind else n
        backward = wall[q, :, a] if not blind else n
        threat = backward * inv * skill
        opportunity = forward * out * skill[q, a, None]
        strike = peak(threat)
        offer = peak(opportunity)
        compat = np.maximum(opportunity, threat)
        if not blind and key in ["view", "later"] and a is m:
            u[key + "_line"] = peak(forward | backward).astype(bool)
            u[key + "_busy"] = peak(compat)
            u[key + "_actor"] = np.where(n, compat + 0.05 * (out + inv), -1).argmax(1)
        return np.c_[
            peak(forward),
            peak(backward),
            offer,
            strike,
            peak(opportunity * threat),
            peak(hot * threat),
            peak(twice * out * forward),
            offer * hot[q, a],
            strike * hot[q, a],
            peak(forward * out),
            peak(backward * inv),
            offer * u["support"],
            strike * u["support"],
            offer * u["threat"],
            strike * u["threat"],
            peak(threat * amount),
        ]

    current = rival("view", m)
    here = aim["view"]
    mhit = labels[q, m, :]
    mhurt = labels[q, :, m]
    dist = np.exp(-norm(x[:, :, :3] - x[q, m, None, :3]) / 700)
    state = np.c_[
        peak(here[q, m, :]),
        peak(here[q, :, m]),
        peak(dist),
        peak(here[q, m, :] * dist),
        peak(here[q, :, m] * dist),
        peak(mhit),
        peak(mhurt),
        peak(hot * dist),
        peak(mhit * here[q, m, :]),
        peak(mhurt * here[q, :, m]),
    ]
    present = np.c_[focus, current, state]

    def branch(who=m, back=False, blind=False):
        keys = ("back", "back_far") if back else ("ahead", "later")
        return np.column_stack([rival(key, who, blind) for key in keys])

    path = branch()
    route = np.c_[present, path]
    u["silent"] = ~(hot[q, m] | prior[q, m])
    u["min_angle"] = peak(np.maximum(here[q, m, :], here[q, :, m]))
    u["mobile"] = speed[q, m] > 0.5
    reverse = trace["back_far"][ix]
    u["reverse_line"] = peak(reverse[q, m, :] | reverse[q, :, m]).astype(bool)
    guns, steps, stale = hearing(t, u, m)
    other_gun, other_step, _ = hearing(t, u, u["peer"])
    return dict(
        shared=core,
        focus=focus,
        present=present,
        route=route,
        reverse=np.c_[present, branch(back=True)],
        kinetic=np.c_[present, branch(blind=True)],
        peer=np.c_[present, branch(u["peer"])],
        sound=np.c_[route, guns, steps],
        prior=np.c_[route, stale],
        other=np.c_[route, other_gun, other_step],
        gun=np.c_[route, guns],
    )


def fit(t, u, forms, y):
    fitted = {k: {} for k in t["folds"]}
    eligible = np.ones(len(y), bool)
    for key, x in forms.items():
        assert np.isfinite(x).all()
        out = ridge(x, y, eligible, u["group"], t["folds"], 48, True)
        for split, p in out.items():
            p = p.clip(0.00001, 0.99999)
            p[:, :7] /= p[:, :7].sum(1, keepdims=True)
            fitted[split][key] = p
    return fitted


def subgroups(u):
    first = np.unique(u["r"], return_index=True)[1]
    once = np.unique(np.c_[u["r"], u["wound"], u["i"], u["j"]], axis=0, return_index=True)[1]
    quiet = u["silent"]
    return dict(
        all=u["q"] >= 0,
        first=np.isin(u["q"], first),
        once=np.isin(u["q"], once),
        hidden=~u["view_line"],
        new=(~u["view_line"]) & u["later_line"],
        alternate=u["peer"] != u["m"],
        threat=u["threat"] > 0.20,
        ready=u["support"] > 0.20,
        watch=u["support"] > 0.1,
        stop=u["stop"],
        quiet=quiet,
    )


def evaluate(u, names, y, bank):
    rows = []
    subs = subgroups(u)
    pairs = [
        ("focus", "shared"),
        ("present", "focus"),
        ("route", "present"),
        ("route", "kinetic"),
        ("route", "reverse"),
        ("route", "peer"),
        ("sound", "route"),
        ("sound", "prior"),
        ("sound", "other"),
        ("sound", "gun"),
    ]
    tests = dict(fight=slice(7))
    tests.update({name: slice(j + 7, j + 8) for j, name in enumerate(names)})
    for panel, models in bank.items():
        for a, b in pairs:
            for name, sl in tests.items():
                if panel != "strict" and name not in [
                    "fight",
                    "separate",
                    "lost",
                    "exposed",
                    "external",
                    "win",
                    "divert",
                ]:
                    continue
                p = models[a][:, sl]
                base = models[b][:, sl]
                loss = ((p - y[:, sl]) ** 2).sum(1)
                prev = ((base - y[:, sl]) ** 2).sum(1)
                if name == "fight":
                    rate = 1 - y[:, 6]
                    prediction = 1 - p[:, 6]
                else:
                    rate = y[:, sl].ravel()
                    prediction = p.ravel()
                for subset, m in subs.items():
                    if subset != "all" and (
                        panel != "strict"
                        or (a, b) not in [("route", "present"), ("route", "peer"), ("sound", "route")]
                        or name not in ["fight", "separate", "divert", "lost", "exposed", "external", "win"]
                    ):
                        continue
                    gap = prev[m] - loss[m]
                    rows.append(
                        dict(
                            test=name,
                            model=a,
                            ref=b,
                            split=panel,
                            subset=subset,
                            n=m.sum(),
                            events=rate[m].sum(),
                            rate=rate[m].mean(),
                            expected=prediction[m].mean(),
                            err=loss[m].mean(),
                            prev=prev[m].mean(),
                            gain=gap.mean(),
                            **stats(u["frame"][m], gap),
                        )
                    )
    return pd.DataFrame(rows)


def compare(u, names, y):
    rows = []
    targets = {
        key: y[:, 7 + names.index(key)].astype(bool)
        for key in ["separate", "divert", "late", "lost", "assist", "external", "trade", "costly", "win"]
    }
    targets["exposed"] = u["death"][u["q"], u["m"]] <= 128
    targets["m_fire"] = u["fire"][u["q"], u["m"]] <= 64
    hidden = np.flatnonzero(~u["view_line"])
    cell = np.column_stack(
        [
            u["silent"],
            u["mobile"],
            u["support"] > 0.12,
            u["threat"] > 0.12,
            np.digitize(u["min_angle"], np.exp(-np.array([60, 20, 5]) / 12)),
            u["stop"],
        ]
    )
    rows.extend(
        strata(u, hidden, cell[hidden], targets, [("opening", u["later_line"]), ("backwards", u["reverse_line"])])
    )
    return pd.DataFrame(rows)


def strata(t, idx, cell, tasks, contrasts):
    rows = []
    source = pd.factorize(pd.MultiIndex.from_arrays(cell.T))[0]
    n = source.max() + 1
    series = pd.factorize(t["frame"].series[idx])[0]
    m = series.max() + 1
    rng = np.random.default_rng(834)
    w = np.vstack([np.ones(m), rng.multinomial(m, np.ones(m) / m, 2000)])

    def counts(values):
        a = np.zeros((m, n))
        np.add.at(a, (series, source), values)
        return w @ a

    for name, direction in contrasts:
        take = direction[idx]
        yes, no = counts(take), counts(~take)
        denom = (yes + no).clip(min=1)
        effective = (yes * no / denom).sum(1)
        valid = (yes[0] * no[0] > 0)[source]
        for key, s in tasks.items():
            a = (counts(take & s[idx]) * no / denom).sum(1) / effective
            b = (counts(~take & s[idx]) * yes / denom).sum(1) / effective
            interval = np.quantile(a - b, [0.025, 0.975])
            rows.append(
                dict(
                    test=key,
                    model=name,
                    ref="unchanged",
                    subset="matched",
                    split="descriptive",
                    n=valid.sum(),
                    opened=(valid & take).sum(),
                    rate=a[0],
                    expected=b[0],
                    gain=a[0] - b[0],
                    series_low=interval[0],
                    series_high=interval[1],
                )
            )
    return rows


def calls(u, y, names, bank):
    rows = []
    for model in ["present", "route", "sound"]:
        p = bank["strict"][model]
        actor = u["view_actor" if model == "present" else "later_actor"]
        for key, levels in [
            ("separate", [0.15, 0.3, 0.5]),
            ("late", [0.1, 0.2]),
            ("external", [0.35, 0.5]),
            ("divert", [0.15, 0.3]),
        ]:
            h = 7 + names.index(key)
            score = p[:, h]
            for sub, mask in [("alert", u["q"] >= 0), ("hidden_alert", ~u["view_line"])]:
                for lev in levels:
                    bins = alerts(u, 0, mask & (score >= lev), score)
                    good = bins[y[bins, h] > 0]
                    if len(bins) < 2:
                        continue
                    row = dict(
                        test=key,
                        model=model,
                        split="strict",
                        subset=sub,
                        n=len(bins),
                        threshold=lev,
                        events=len(good),
                        rate=len(good) / len(bins),
                        expected=score[bins].mean(),
                    )
                    if key in ["separate", "late"] and len(good):
                        lag = u["lag"][good]
                        who = u["who"][good]
                        shot = u["fire"][good, u["m"][good]]
                        opp = u["fire"][good, who]
                        early = np.minimum.reduce([lag, shot, opp]) >= 16
                        named = who == actor[good]
                        role = np.where(p[good, 4] >= p[good, 5], 4, 5)
                        row.update(
                            lead=np.median(lag) / 64,
                            early=early.sum(),
                            named=named.sum(),
                            directed=(named & (role == u["role"][good])).sum(),
                        )
                    rows.append(row)
                    if key == "separate" and lev == 0.15 and model == "route":
                        delta = score - bank["strict"]["present"][:, h]
                        for select in [good, bins[y[bins, h] == 0]]:
                            for a in select[np.argsort(-delta[select])[:2]]:
                                rec = u["frame"].iloc[a]
                                print(
                                    sub,
                                    rec.demo,
                                    rec["round"],
                                    u["r"][a],
                                    u["tick"][a],
                                    u["wound"][a],
                                    *[slot(u[key][a]) for key in ["i", "j", "k", "l", "m", "later_actor", "who"]],
                                    "role",
                                    u["role"][a],
                                    u["lag"][a],
                                    "p",
                                    round(score[a] - delta[a], 3),
                                    round(score[a], 3),
                                    "fire",
                                    u["fire"][a].tolist(),
                                    "death",
                                    u["death"][a].tolist(),
                                    "win",
                                    u["win"][a],
                                )
    return pd.DataFrame(rows)


def main():
    t = cohort()
    outcomes(t, labels(t))
    trace, pos, base = traces(t)
    u = nominate(t, trace, pos)
    y, names = events(t, u)
    forms = design(t, u, trace, pos, base)
    bank = fit(t, u, forms, y)
    table = pd.concat([evaluate(u, names, y, bank), calls(u, y, names, bank), compare(u, names, y)], ignore_index=True)
    table.to_csv(OUT / "bastnasitecue.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            table.test.eq("fight") & table.split.eq("strict") & table.subset.eq("all"),
            ["model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

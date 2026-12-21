"""Prospective personal trade forecasts on development preplant player-clocks.

Every living slot j receives a forecast. Primary quiet set requires >=2
live opponents by public roster and no personal gunfire, HP decline or
sampled potential opponent presence in the past second. No future event
selects forecasts, cards or candidates. Views sample zero, .5 and 1s ago
with map, smoke, nominal FOV and flash estimates. No unseen enemy position
or identity enters the model. Friendly and public telemetry assumed.
Step estimates a local anonymous player_sound pulse without a friendly
match in the same 125ms bin. Use all messages with interpolated listener
positions and reported radii. Loud uses retained nonstep messages of radius
>=800. No message means zero. These proxies cannot prove perception.

Kill means j kills an opponent within +1..192 ticks while surviving the
kill tick. Require a unique first victim. Trade means that after this kill
a different opponent kills j in the next 1..128 ticks. Include all weapons.
Later kills by j do not restart this horizon. Short rounds without a trade
remain negatives. Reply is a conditional forecast trained on kills only,
applied prospectively. Risk multiplies kill and reply probabilities.
Untraded is kill times one minus reply. Direct learns the joint outcome
without this factorization. Fixed_kill and fixed_reply change only the
other component. Long multiplies delayed-kill and reply probabilities.
Early is the direct delayed-trade model. Timely success requires >=64 ticks
until first focal firearm discharge, opposing firearm damage either way or
kill. Clean also requires no earlier cross-team damage by any weapon.
No statement about first contact elsewhere in the game is implied.

State includes score-independent clock, health, weapon, motion, gunfire,
view and team activity. Self adds the last half-second step cue. Prior
uses the preceding half second. Ally uses nearest living teammate, zero
when absent. Total adds counts of squad listeners including self in both
periods. Plus_self is the main assignment on top of total. Loud adds wide
nonstep cues. Reaction adds motion interactions. Pulse tests the number
of occupied excess bins beyond simple presence. Binary duplicates plus_self.
Both adds prior presence. Mine adds counts beyond one to both plus squad
count totals. Past substitutes counts from one second earlier. Timing adds
occupied edges and adjacency. Restricted refits train on quiet only. Sound
refits remove the two demos lacking step messages from training and scoring.
Training uses pooled development ridge fits excluding both test teams,
event and map. Positive gain favors model over reference in Brier score.
Pointwise series bootstrap intervals hold fits fixed. Thresholds exploratory.

Calls are first per round or player-round crossing threshold, breaking
same-pause ties by highest score then slot. Events count actual trades,
including for ranking by other objectives. Estimate is mean main joint
risk, model_mean is mean triggering score. First, lead and death measure
median seconds to first firearm event as above, kill and death on successes.
Paired contrasts average within mixed quiet team-clocks with equal weight
per team-clock. Calibration gain is observed minus forecast. Update alone
matches realized kills to later Larch forecasts by round, actor and exact
kill tick. Its matched cohort is selected for intervening injury, a kill
and survival through the later cutoff. Compare conditional scores only.
Update lead reports elapsed time between forecasts.

Local deck uses ordinary absolute development row r, player j and nearest
ally i (-1 if none). Outcome-only fields are kill_lag, victim, death,
trader, traded, lag (incoming), outgoing, fire, first, allfirst and full.
Death covers up to 320 ticks, incoming, outgoing and fire 192. Missing
times use 999. Trader holds the death attacker even on non-trades. Full
means a kill and an entire two seconds of remaining round after that kill.
"""

import itertools

import numpy as np
import pandas as pd
from bayview16 import fit
from coveview16 import identities
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def labels(d, t):
    r, j = t["r"], t["j"]
    with np.load(OUT / "outcomes-local.npz") as f:
        when = f["when"][r]
        who = f["who"][r]
        hits = f["damage"]
    k = np.arange(len(r))
    death = np.where(when[k, j] > 0, when[k, j], 999)
    trader = who[k, j]
    opp = np.arange(10) // 5 != j[:, None] // 5
    events = (when > 0) & (when <= 192) & opp & (who == j[:, None])
    lag = np.where(events, when, 999)
    kill_lag = lag.min(1)
    unique = (lag == kill_lag[:, None]).sum(1) == 1
    kill = (kill_lag < death) & unique
    victim = np.where(kill, lag.argmin(1), -1)
    kill_lag = np.where(kill, kill_lag, 999)
    traded = kill & (death <= kill_lag + 128) & (trader >= 0) & (trader // 5 != j // 5) & (trader != victim)
    assert not (traded & (t["opp"] <= 1)).any()
    # Independently verify the labeled deaths at exact demo ticks.
    events = np.load(OUT / "popfire-local.npz")["events"]
    event_rows = events[events[:, 5] == 1]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    representative = np.full(group.max() + 1, len(d))
    np.minimum.at(representative, group, np.arange(len(d)))
    ticks = clock(d)[r]
    death_set = {tuple(row) for row in event_rows[:, :4]}
    for b in np.flatnonzero(kill):
        key = representative[group[r[b]]]
        assert (key, ticks[b] + kill_lag[b], j[b], victim[b]) in death_set
        if traded[b]:
            assert (key, ticks[b] + death[b], trader[b], j[b]) in death_set
    next_fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r, j]
    fire = np.where(next_fire > 0, next_fire, 999)
    damage = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")

    def earliest(g):
        return np.where((g > 0) & (g <= 192), g, 999).min(1)

    incoming = earliest(damage[r, :, j, 0])
    outgoing = earliest(damage[r, j, :, 0])
    first = np.minimum.reduce([fire, incoming, outgoing, kill_lag])
    allfirst = np.minimum.reduce([first, earliest(hits[r, :, j]), earliest(hits[r, j, :]), death])
    full = (round_limits(d)[r] >= kill_lag + 128) & kill
    return dict(
        kill_lag=kill_lag,
        victim=victim,
        death=death,
        trader=trader,
        traded=traded,
        lag=incoming,
        outgoing=outgoing,
        fire=fire,
        first=first,
        allfirst=allfirst,
        full=full,
    )


def design(d, h):
    with np.load(OUT / "isleview-local.npz") as f:
        t = {
            k: f[k]
            for k in [
                "r",
                "i",
                "count",
                "turn",
                "step",
                "shot",
                "loud",
                "quiet",
                "older",
                "armed",
                "brake",
                "near_shot",
                "change",
                "earlier",
            ]
        }
    j = t.pop("i")
    r = t["r"]
    team = t.pop("count")
    row = np.arange(len(j))
    s = np.arange(10)
    live = h[r, -1, :, 5] > 0
    opp = live.sum(1) - team
    valid = (j[:, None] // 5 == s // 5) & live & (j[:, None] != s)
    dist = norm(h[r, -1, :, :3] - h[r, -1, j, None, :3])
    gap = np.where(valid, dist, 9000)
    i = np.where(team > 1, gap.argmin(1), -1)
    lookup = np.full((len(d), 10), -1)
    lookup[r, j] = row
    peers = lookup[r]
    nearest = peers[row, i]
    assert (valid.sum(1) + 1 == team).all() and np.all(nearest[team > 1] >= 0)

    def sum_live(mask):
        return (mask[peers] * valid).sum(1)

    with np.load(OUT / "bayview-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["i"], j)
        previous = f["past"]
    with np.load(OUT / "pastview-local.npz") as f:
        presence = (f["possible"][:, -3:] & (s[:, None] // 5 != s // 5)).any(-1)[r, :, j]
        flash = f["flash"][r, -1, j]
    shot = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    ammo = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    sec = d.seconds.to_numpy()[r] / 100
    current = h[r, -1, j]
    past = h[r, -2, j]
    move = current[:, :2] - past[:, :2]
    yaw = np.deg2rad(current[:, 3])
    travel = norm(move)
    along = move[:, 0] * np.cos(yaw) + move[:, 1] * np.sin(yaw)
    across = abs(move[:, 0] * np.sin(yaw) - move[:, 1] * np.cos(yaw))
    ally_step = (team > 1) & t["step"][nearest]
    step = t["step"]
    t.update(
        j=j,
        i=i,
        opp=opp,
        team=team,
        gap=gap.min(1),
        hp=current[:, 5],
        seen=presence[:, -1],
        travel=travel,
        ally_step=ally_step,
        old_step=previous,
        seconds=sec * 100,
    )
    np.testing.assert_array_equal(t["quiet"], ~presence.any(1) & ~shot.any(1) & (h[r, -3, j, 5] == current[:, 5]))
    base = np.c_[
        np.ones(len(r)) * 4,
        j < 5,
        team,
        team == 1,
        opp,
        opp == 2,
        sec,
        sec * sec,
        sec < 0.2,
        sec > 0.8,
        current[:, 5:8] / [100, 100, 5000],
        ammo[:, 1].clip(0, 30) / 30,
        ammo[:, 2],
        t["armed"],
        current[:, 11],
        abs(current[:, 4]) / 45,
        flash > 0,
        travel / 125,
        along / 125,
        across / 125,
        t["turn"] / 90,
        t["brake"],
        current[:, 5] < past[:, 5],
        current[:, 5] < h[r, -3, j, 5],
        shot.clip(max=5) / 5,
        shot > 0,
        t["quiet"],
    ]
    screen = np.c_[presence, presence.any(1), presence[:, -1] & ~presence[:, -2], presence[:, -1] & t["shot"]]
    context = np.c_[
        np.exp(-t["gap"] / 500),
        t["gap"] <= 300,
        t["change"] / 125,
        sum_live(~t["quiet"]),
        sum_live(t["armed"]),
        sum_live(t["shot"]),
        t["near_shot"],
    ]

    def with_cue(a):
        return np.c_[a, a & t["quiet"], a & t["shot"], a & t["seen"]]

    total = np.c_[sum_live(step) + step, sum_live(previous) + previous]
    movement = np.c_[
        step * t["brake"],
        step * (t["turn"] >= 20),
        step * across / 125,
        step * along / 125,
        step * t["near_shot"],
        step * ally_step,
    ]
    current_state = ["base", "screen", "context"]
    blocks = dict(
        base=base,
        screen=screen,
        context=context,
        self=with_cue(step),
        prior=with_cue(previous),
        ally=with_cue(ally_step),
        total=total,
        loud=with_cue(t["loud"]),
        reaction=movement,
    )
    plans = dict(base=["base"], sight=["base", "screen"], state=current_state)
    for key in ["self", "prior", "ally", "total"]:
        plans[key] = current_state + [key]
    for key in ["self", "prior", "ally"]:
        plans["plus_" + key] = plans["total"] + [key]
    plans["loud"] = plans["plus_self"] + ["loud"]
    plans["reaction"] = plans["loud"] + ["reaction"]
    offsets = {}
    q = 0
    for key, block in blocks.items():
        offsets[key] = np.arange(q, q + block.shape[1])
        q += block.shape[1]
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    return t, x, {name: np.concatenate([offsets[u] for u in spec]) for name, spec in plans.items()}


def first(t, seq, mask, prob):
    k = np.flatnonzero(mask)
    a = k[np.lexsort((t["j"][k], -prob[k], t["r"][k]))]
    return a[np.unique(seq[a], return_index=True)[1]]


def evaluate(d, t, p, u, rows):
    r, j = t["r"], t["j"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    kill = u["kill_lag"] <= 192
    trade = u["traded"]
    timely = trade & (u["first"] >= 64)
    contact = u["first"] <= 192
    gap = t["gap"]
    allowed = t["opp"] >= 2
    q = t["quiet"] & allowed
    for group, mask in dict(
        quiet=q, all=allowed, step=q & t["step"], healthy=q & (t["hp"] == 100), ally=q & (t["team"] >= 2)
    ).items():
        for key, y, prob, bounds in [
            ("risk", trade, p["risk"], [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 1.1]),
            ("long", timely, p["long"], [0, 0.001, 0.002, 0.005, 0.01, 0.02, 1.1]),
            ("reply", trade, p["reply"], [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1.1]),
            ("kill", kill, p["kill"], [0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 1.1]),
        ]:
            scope = mask & kill if key == "reply" else mask
            for left, right in itertools.pairwise(bounds):
                k = scope & (prob >= left) & (prob < right)
                if k.sum() < 30:
                    continue
                rows.append(
                    dict(
                        score="calibration",
                        scope=group,
                        task=key,
                        threshold=left,
                        n=k.sum(),
                        events=y[k].sum(),
                        rate=y[k].mean(),
                        estimate=prob[k].mean(),
                        **bootstrap(d, r[k])(y[k] - prob[k]),
                    )
                )
        identities = {"round": seq, "player": seq * 10 + j} if group == "quiet" else {"round": seq}
        for name, identity in identities.items():
            for model, cuts in dict(
                risk=[0.01, 0.02, 0.03],
                long=[0.005, 0.01, 0.015],
                direct=[0.01, 0.02, 0.03],
                kill=[0.05, 0.1, 0.15],
                reply=[0.2, 0.25, 0.30],
                loud_risk=[0.01, 0.02],
                pulse=[0.01, 0.02, 0.04, 0.06],
                pulse_long=[0.01, 0.02, 0.03],
            ).items():
                if group not in ["quiet", "all"] and model not in ["risk", "long"]:
                    continue
                prob = p[model]
                for cut in cuts:
                    a = first(t, identity, mask & (prob >= cut), prob)
                    if len(a) < 25:
                        continue
                    ok = trade[a]
                    b = a[ok]
                    rows.append(
                        dict(
                            score="call",
                            scope=group,
                            task=name,
                            model=model,
                            threshold=cut,
                            opportunity=np.unique(identity[mask]).size,
                            n=len(a),
                            events=ok.sum(),
                            false=(~ok).sum(),
                            rate=ok.mean(),
                            estimate=p["risk"][a].mean(),
                            model_mean=prob[a].mean(),
                            kills=kill[a].sum(),
                            contact=contact[a].sum(),
                            dead=(u["death"][a] <= 192).sum(),
                            full=u["full"][a].sum(),
                            clean=(u["allfirst"][b] >= 64).sum(),
                            delayed=timely[a].sum(),
                            half=(u["first"][b] >= 32).sum(),
                            first=np.median(u["first"][b]) / 64 if len(b) else np.nan,
                            lead=np.median(u["kill_lag"][b]) / 64 if len(b) else np.nan,
                            death=np.median(u["death"][b]) / 64 if len(b) else np.nan,
                            **bootstrap(d, r[a])(ok.astype(float)),
                        )
                    )
    # Contrasts do not condition on later combat. Keep quiet owner and
    # quiet teammates with differing recent potential step activity.
    team = r * 2 + j // 5

    def contrast(tag, mask):
        left = mask & t["step"]
        right = mask & ~t["step"]
        a = np.bincount(team[left], minlength=2 * len(d))
        b = np.bincount(team[right], minlength=2 * len(d))
        both = (a * b) > 0
        ci = bootstrap(d, np.flatnonzero(both) // 2)
        for key, v in dict(
            kill=kill,
            trade=trade,
            late=timely,
            contact=contact,
            untraded=kill & ~trade,
            death=u["death"] <= 192,
            residual=trade - p["base"],
            full=trade - p["risk"],
            prior=t["old_step"],
            hp=t["hp"],
            distance=gap,
        ).items():
            x = np.bincount(team[left], v[left], minlength=len(a))[both] / a[both]
            y = np.bincount(team[right], v[right], minlength=len(a))[both] / b[both]
            rows.append(
                dict(score="paired", scope=tag, task=key, n=both.sum(), rate=x.mean(), baseline=y.mean(), **ci(x - y))
            )

    contrast("quiet", q)
    contrast("healthy", q & (t["hp"] == 100))
    contrast("fresh", q & ~t["old_step"])
    contrast("prior", q & t["old_step"])
    # Each round casts one vote before stratification on cues. A player
    # must have the largest score among quiet allies at that first clock.
    for name, flag in dict(current=t["step"], prior=t["old_step"], ally=t["ally_step"], near=gap < 300).items():
        for use in [True, False]:
            b = first(t, seq, q, p["base"])
            k = b[flag[b] == use]
            rows.append(
                dict(
                    score="initial",
                    scope=name,
                    task=str(use),
                    n=len(k),
                    events=trade[k].sum(),
                    kills=kill[k].sum(),
                    rate=trade[k].mean(),
                    estimate=p["risk"][k].mean(),
                    **bootstrap(d, r[k])(trade[k].astype(float)),
                )
            )


def sensitivity(d, t, x, forms, u, p, rows):
    r = t["r"]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    log = np.load(OUT / "popfire-local.npz")["events"]
    has = np.isin(demos, demos[log[log[:, 5] == 3, 0]])
    assert len(np.unique(demos[~has])) == 2
    ids = t["quiet"] & (t["opp"] >= 2)
    sub = {key: forms[key] for key in ["state", "self", "total", "plus_self", "plus_ally", "plus_prior"]}
    for name, keep in dict(sound=has[r], restricted=ids).items():
        pred, b = fit_models(d, t, x, sub, u, keep)
        a = ids[keep]
        index = np.flatnonzero(keep)
        for key, y, probs, mask in [
            ("kill", u["kill_lag"] <= 192, {k: v[:, 0] for k, v in pred.items()}, a),
            ("reply", u["traded"], b, a & (u["kill_lag"][keep] <= 192)),
            ("factor", u["traded"], {k: v[:, 0] * b[k] for k, v in pred.items()}, a),
        ]:
            ci = bootstrap(d, r[index[mask]])
            labels = y[index[mask]]
            err = {k: (v[mask] - labels) ** 2 for k, v in probs.items()}
            for model, ref in [
                ("self", "state"),
                ("plus_self", "total"),
                ("plus_self", "plus_prior"),
                ("plus_self", "plus_ally"),
            ]:
                rows.append(
                    dict(
                        score="sensitivity",
                        scope=name,
                        task=key,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        events=labels.sum(),
                        rate=labels.mean(),
                        estimate=probs[model][mask].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )


def bits(d, h, t):
    from tideview16 import check, pool, render

    path = OUT / "marshview-rhythm-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], t["r"])
            np.testing.assert_array_equal(f["j"], t["j"])
            return f["bits"]
    files = [OUT / "tideview_local" / f"{a}_{b}.npz" for a, b in d.groupby(["series", "demo"]).indices]
    assert len(files) == 83
    raw = np.vstack([np.load(f)["rows"] for f in files])
    pre = np.unique(t["r"])
    rows, last, _ = check(raw, d, pre)
    full, friendly, _ = render(h, pre, rows, last)
    active = pool(full) & ~pool(friendly)
    np.testing.assert_array_equal(active[:, 0].any(1), t["step"])
    np.testing.assert_array_equal(active[:, 1].any(1), t["old_step"])
    np.savez_compressed(path, r=t["r"], j=t["j"], bits=active)
    return active


def pulse(d, h, t, x, forms, u, p, rows):
    b = bits(d, h, t)
    counts = b.sum(2)
    r, j = t["r"], t["j"]
    active = t["opp"] >= 2
    quiet = t["quiet"] & active
    ally = t["i"]
    index = np.full((len(d), 10), -1)
    index[r, j] = np.arange(len(r))
    near = index[r, ally]
    team = r * 2 + j // 5
    total = np.column_stack([np.bincount(team, c)[team] for c in counts[:, :2].T])
    other = np.where((ally >= 0)[:, None], counts[near, :2], 0)
    extras = counts[:, :2]
    total_excess = total.copy()
    for k in range(2):
        total_excess[:, k] -= np.bincount(team, counts[:, k] > 0)[team]

    def extra(c):
        val = np.maximum(c - 1, 0)
        return np.c_[val, val * quiet[:, None], val[:, 0] * t["seen"], val[:, 0] * t["shot"]]

    def moments(v):
        aa = v[:, :2]
        return np.c_[aa[:, :, 0], aa[:, :, 3], (aa[:, :, :-1] & aa[:, :, 1:]).any(2)]

    base = x[:, forms["plus_self"]]
    part = dict(
        base=base,
        old=t["old_step"][:, None],
        total=total_excess,
        mine=extra(extras),
        past=extra(counts[:, 2:]),
        ally=extra(other),
        timing=moments(b),
        reverse=moments(b[:, 2:]),
    )
    spec = dict(binary=["base"], both=["base", "old"], count=["base", "old", "mine"], team=["base", "old", "total"])
    for key in ["mine", "past", "ally"]:
        spec[key] = spec["team"] + [key]
    for key in ["timing", "reverse"]:
        spec[key] = spec["mine"] + [key]
    offset = 0
    loc = {}
    for key, block in part.items():
        loc[key] = np.arange(offset, offset + block.shape[1])
        offset += block.shape[1]
    basis = {key: np.concatenate([loc[c] for c in cols]) for key, cols in spec.items()}
    matrix = np.column_stack(list(part.values()))
    trade = u["traded"]
    kill = u["kill_lag"] <= 192
    for name, keep in dict(all=r >= 0, restricted=quiet).items():
        direct, cond = fit_models(d, t, matrix, basis, u, keep)
        use = quiet[keep]
        if name == "all":
            t.update(bins=counts[:, 0], old_bins=counts[:, 1])
            p.update(
                pulse=direct["mine"][:, 0] * cond["mine"],
                pulse_kill=direct["mine"][:, 0],
                pulse_reply=cond["mine"],
                pulse_direct=direct["mine"][:, 1],
                pulse_long=direct["mine"][:, 3] * cond["mine"],
            )
            np.testing.assert_allclose(direct["binary"][:, 0], p["kill"], atol=1e-6)
        for label, target, value in [
            ("kill", kill, {k: v[:, 0] for k, v in direct.items()}),
            ("reply", trade, cond),
            ("direct", trade, {k: v[:, 1] for k, v in direct.items()}),
            ("risk", trade, {k: v[:, 0] * cond[k] for k, v in direct.items()}),
            ("long", trade & (u["first"] >= 64), {k: v[:, 3] * cond[k] for k, v in direct.items()}),
        ]:
            m = use & kill[keep] if label == "reply" else use
            ci = bootstrap(d, r[keep][m])
            target = target[keep][m]
            err = {k: (v[m] - target) ** 2 for k, v in value.items()}
            for model, ref in [
                ("both", "binary"),
                ("count", "both"),
                ("mine", "binary"),
                ("mine", "team"),
                ("mine", "ally"),
                ("mine", "past"),
                ("timing", "mine"),
                ("timing", "reverse"),
            ]:
                rows.append(
                    dict(
                        score="pulse",
                        scope=name,
                        task=label,
                        model=model,
                        ref=ref,
                        n=len(target),
                        events=target.sum(),
                        rate=target.mean(),
                        estimate=value[model][m].mean(),
                        loss=err[model].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[model]),
                    )
                )
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    now = counts[:, 0]
    then = counts[:, 1]
    for name, flag in dict(
        silent=now == 0,
        one=now == 1,
        two=now == 2,
        three=now >= 3,
        multiple=now >= 2,
        adjacent=(b[:, 0, :-1] & b[:, 0, 1:]).any(1),
        fresh=(now > 0) & (then == 0),
        repeat=(now > 0) & (then > 0),
        dense=now + then >= 5,
        first=quiet,
    ).items():
        for scope, a in dict(all=np.flatnonzero(quiet & flag), call=first(t, seq, quiet & flag, p["pulse"])).items():
            ok = trade[a]
            hits = a[ok]
            good = a[kill[a]]
            rows.append(
                dict(
                    score="density",
                    scope=scope,
                    model=name,
                    n=len(a),
                    events=ok.sum(),
                    kills=len(good),
                    false=(~ok).sum(),
                    rate=ok.mean(),
                    estimate=p["pulse"][a].mean(),
                    baseline=p["risk"][a].mean(),
                    estimate_reply=p["pulse_reply"][good].mean(),
                    reply=trade[good].mean(),
                    delayed=(u["first"][hits] >= 64).sum(),
                    clean=(u["allfirst"][hits] >= 64).sum(),
                    lead=np.median(u["kill_lag"][hits]) / 64 if len(hits) else np.nan,
                    **bootstrap(d, r[a])(ok.astype(float)),
                )
            )


def update(d, t, u, p, rows):
    # Retrospective bridge only. Scores are fixed, the future matching
    # fields are never used in any model, eligibility filter or alert.
    with np.load(OUT / "larchview-local.npz") as f:
        z = {k: f[k] for k in ["kill", "r", "j", "tick", "kill_age", "traded", "trade_score", "step", "seen"]}
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ticks = clock(d)
    r = t["r"]
    m = (u["kill_lag"] <= 192) & (t["opp"] >= 2)
    pre = pd.DataFrame(dict(r=group[r[m]], j=t["j"][m], tick=ticks[r[m]] + u["kill_lag"][m], pre=np.flatnonzero(m)))
    k = z["kill"]
    after = pd.DataFrame(
        dict(r=group[z["r"][k]], j=z["j"][k], tick=z["tick"][k] - z["kill_age"][k], post=np.flatnonzero(k))
    )
    joined = pre.merge(after, validate="one_to_one")
    a, b = joined.pre.to_numpy(), joined.post.to_numpy()
    np.testing.assert_array_equal(u["traded"][a], z["traded"][b])
    unseen = ~z["seen"][b]
    quiet = t["quiet"][a]
    for scope, mask in dict(
        all=a >= 0,
        quiet=quiet,
        no_view=quiet & unseen,
        seen=quiet & ~unseen,
        fresh=quiet & z["step"][b] & ~t["step"][a],
        gone=quiet & ~z["step"][b] & t["step"][a],
        early=quiet & (u["allfirst"][a] >= 64),
    ).items():
        if mask.sum() < 25:
            continue
        before = a[mask]
        post = b[mask]
        truth = u["traded"][before]
        ci = bootstrap(d, r[before])
        for key in ["reply", "pulse_reply"]:
            held = z["trade_score"][post]
            prior = p[key][before]
            loss = (held - truth) ** 2
            other = (prior - truth) ** 2
            rows.append(
                dict(
                    score="update",
                    scope=scope,
                    model="after",
                    ref=key,
                    n=len(before),
                    events=truth.sum(),
                    rate=truth.mean(),
                    estimate=held.mean(),
                    prior=prior.mean(),
                    loss=loss.mean(),
                    baseline=other.mean(),
                    lead=np.median((z["tick"][post] - ticks[r[before]]) / 64),
                    **ci(other - loss),
                )
            )


def fit_models(d, t, x, forms, u, keep):
    r = t["r"][keep]
    kill = u["kill_lag"][keep] <= 192
    trade = u["traded"][keep]
    allowed = t["opp"][keep] >= 2
    early = u["first"][keep] < 64
    direct = fit(d, r, x[keep] / 2, np.column_stack([kill, trade, trade & ~early, kill & ~early]), forms)
    conditional = identities(d, r, x[keep] / 2, forms, trade.astype(float), kill & allowed)
    for key, prob in direct.items():
        prob[~allowed, 1:3] = 0
        conditional[key] = conditional[key].clip(0, 1) * allowed
    return direct, conditional


def compare(d, t, x, forms, u, rows):
    all_rows = t["r"] >= 0
    direct, conditional = fit_models(d, t, x, forms, u, all_rows)
    main = "plus_self"
    kill = direct[main][:, 0]
    reply = conditional[main]
    p = dict(
        kill=kill,
        reply=reply,
        risk=kill * reply,
        direct=direct[main][:, 1],
        early=direct[main][:, 2],
        long=direct[main][:, 3] * reply,
        untraded=kill * (1 - reply),
        base=direct["state"][:, 0] * conditional["state"],
        step_risk=direct["self"][:, 0] * conditional["self"],
        loud_risk=direct["loud"][:, 0] * conditional["loud"],
    )
    r = t["r"]
    got = u["kill_lag"] <= 192
    trade = u["traded"]
    allowed = t["opp"] >= 2
    test = t["quiet"] & allowed
    contrasts = [
        ("sight", "base"),
        ("state", "sight"),
        ("self", "state"),
        ("self", "prior"),
        ("self", "ally"),
        ("total", "state"),
        ("plus_self", "total"),
        ("plus_self", "plus_prior"),
        ("plus_self", "plus_ally"),
        ("loud", "plus_self"),
        ("reaction", "loud"),
    ]
    groups = dict(
        all=allowed,
        quiet=test,
        healthy=test & (t["hp"] == 100),
        ally=test & (t["team"] >= 2),
        active=allowed & ~test,
        step=test & t["step"],
        silent=test & ~t["step"],
    )
    for scope, mask in groups.items():
        base_ci = bootstrap(d, r[mask])
        cond_ci = bootstrap(d, r[mask & got])
        for task, labels, values in [
            ("kill", got, {k: v[:, 0] for k, v in direct.items()}),
            ("direct", trade, {k: v[:, 1] for k, v in direct.items()}),
            ("reply", trade, conditional),
            ("factor", trade, {k: v[:, 0] * conditional[k] for k, v in direct.items()}),
            ("fixed_kill", trade, {k: kill * conditional[k] for k in direct}),
            ("fixed_reply", trade, {k: v[:, 0] * reply for k, v in direct.items()}),
        ]:
            sub = mask & got if task == "reply" else mask
            summary = cond_ci if task == "reply" else base_ci
            err = {key: (v[sub] - labels[sub]) ** 2 for key, v in values.items()}
            for name, ref in contrasts:
                rows.append(
                    dict(
                        score="brier",
                        task=task,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=sub.sum(),
                        events=labels[sub].sum(),
                        rate=labels[sub].mean(),
                        estimate=values[name][sub].mean(),
                        loss=err[name].mean(),
                        baseline=err[ref].mean(),
                        **summary(err[ref] - err[name]),
                    )
                )
        for model, ref, label in [
            ("risk", "direct", trade),
            ("long", "early", trade & (u["first"] >= 64)),
            ("long", "risk", trade & (u["first"] >= 64)),
        ]:
            a = (p[model][mask] - label[mask]) ** 2
            b = (p[ref][mask] - label[mask]) ** 2
            rows.append(
                dict(
                    score="compare",
                    scope=scope,
                    model=model,
                    ref=ref,
                    n=mask.sum(),
                    events=label[mask].sum(),
                    rate=label[mask].mean(),
                    estimate=p[model][mask].mean(),
                    loss=a.mean(),
                    baseline=b.mean(),
                    **base_ci(b - a),
                )
            )
    return p


def run():
    d, h = development()[:2]
    t, x, forms = design(d, h)
    u = labels(d, t)
    rows = []
    p = compare(d, t, x, forms, u, rows)
    pulse(d, h, t, x, forms, u, p, rows)
    np.savez_compressed(OUT / "marshview-local.npz", **t, **u, **p)
    evaluate(d, t, p, u, rows)
    sensitivity(d, t, x, forms, u, p, rows)
    update(d, t, u, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "marshview.csv", float_format="%.9g", index=False)


if __name__ == "__main__":
    run()

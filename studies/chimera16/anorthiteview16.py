"""Anorthite. Which postplant casualty matters to the round?

Development-only spectator forecasts at active +3/5/10/15/20/25/30s
landmarks, both sides still alive. Label first unique opposing gun
death within five seconds, or none including ties and early endings.
Estimate timing, side and identity on training series; model CT victory
conditional on the realized training branch. At inference integrate
all branches. Primary win Brier vs matched direct logistic, strict folds.
Other outcomes and controls exploratory. No identity or outcome from a
later frame enters features. Smoke, flash, reticle and projected
opportunity are replay estimates. No claim of awareness or causality.

Static includes current sight, smoke, health, clock, readiness, motion,
kit, recent half-second shot/step emissions, recent HP loss and distance-
weighted opposing emissions. Route also uses Axinite 3D projections at
nine locations per player. Keep present viewing direction and smoke fixed.
Weight activation by progress to the planted marker (CT only) and recent
movement. Reverse negates movement, flat removes both directional biases.
Peer cycles projected features among living teammates. Shifted cycles
recent cues instead. Stale moves cues 1.5s earlier. No_guns removes
gunfire channels but keeps HP losses. No_steps removes step channels.
Missing step messages contribute zero. Neither sound nor actual player
sight can be recovered directly. The nobias projection keeps only
opening and maximum incoming exposure, retaining readiness effects.

First = forecast side incidence then conditional actor. Factor instead
learns directional distribution on training cases of a first loss. Death
is any personal death to opposing firearms in the window, including
subsequent ones. Gun = any classified firearm event at ticks 1..63.
Mixture integrates the two gun branches. Clean predicts a unique first
loss directly on all windows with early events as failures. Warning
instead multiplies predicted silence probability by subsequent loss
conditional on silence in training. Both require no gun event in ticks
1..63 for success, including fire, hurt and death. Short rounds are
retained. Quiet is strictly known before forecasts: no prior 32-tick
gunfire and no current clear opposing pair after estimated smoke.

Win models use pooled current and projected features throughout, except
simple. Route integrates conditional win branches for first casualty.
Each branch indicates the player being lost, e.g. their health,
equipment, last kit, access to bomb or proximity gap to teammates.
Uniform redistributes the same side mass over all living players.
Side retains only side and last-player effects. Time_route integrates
early firearm activity and side together. Other win variants change
only the forecast branch probabilities, not the direct inputs.
Training conditional on labels never supplies those labels on held rows.

Strict holds out event, teams and map. Teams permits same map. Maps
holds out map alone. Positive gain reduces Brier (summed for multiple
outcomes) vs static for tactical targets, direct for victory, unless
another comparator is named. Series bootstrap with predictions fixed.
Clocks can overlap. Top is accuracy among positive events, actor only
among events with alternatives on the actual victim side. First calls
choose top player at earliest qualifying clock and gain is observed
minus forecast. Late counts at least 64 ticks to any firearm event on
hits. Lead is median seconds to the casualty among correct calls. Trade
requires a different ally to kill their killer by firearm at +1..128
ticks. Lost means the correctly named victim's side ultimately lost.
Example slots are one-based. Times are in ticks at 64 Hz.
"""

import numpy as np
import pandas as pd
from axiniteview16 import simulate
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.optimize import minimize
from scipy.special import expit
from seleniteview16 import roll
from varisciteview16 import ridge


def load():
    d = development()[0]
    with np.load(OUT / "fusepulse-local.npz") as z:
        t = dict(z)
    with np.load(OUT / "fuseupdate-local.npz") as z:
        assert np.array_equal(z["r"], t["r"]) and np.array_equal(z["tick"], t["tick"])
        t["seconds"] = z["clock"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(raw[:, 0]) >= 0).all()
    n = len(t["r"])
    y = np.zeros((n, 11), bool)
    lag = np.full(n, 999)
    shot = lag.copy()
    trade = lag.copy()
    dead = np.zeros((n, 10), bool)
    ties = 0
    for a, (r, tick) in enumerate(zip(t["r"], t["tick"])):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, ts, i, j, g, k, _ = raw[lo:hi].T
        dt = ts - tick
        shot[a] = dt[(dt > 0) & (g == 1) & (k <= 2)].min(initial=999)
        kill = (k == 1) & (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        m = kill & (dt > 0) & (dt <= 320)
        if m.any():
            dead[a, j[m]] = True
            assert t["live"][a, j[m]].all()
            start = dt[m].min()
            who = np.flatnonzero(m & (dt == start))
            if len(who) != 1:
                ties += 1
                continue
            h = who[0]
            lag[a] = start
            y[a, j[h]] = True
            back = kill & (dt > start) & (dt <= start + 128) & (j == i[h]) & (i != j[h])
            trade[a] = dt[back].min(initial=start + 999) - start
    y[:, -1] = ~y.any(1)
    print(n, len(np.unique(t["r"])), y[:, :10].sum(), ties, (trade < 999).sum(), flush=True)
    return d, t, dict(first=y, lag=lag, shot=shot, trade=trade, dead=dead, win=d.win.to_numpy()[t["r"]] == 0)


def sides(x):
    return x.reshape(len(x), 2, 5, *x.shape[2:])


def repeat(x):
    return np.repeat(x, 5, axis=1)


def inputs(d, t):
    lines, weights = simulate(d=d, t=t)
    x = t["x"][:, -1]
    live = t["live"]
    age = t["age"][:, None]
    hp = x[:, :, 5] / 100
    kit = x[:, :, 15] > 0
    gear = x[:, :, 7] / 5500
    busy = x[:, :, 12] > 0
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    blind = x[:, :, 14] > 0
    route = t["route"][:, -1].clip(0, 5000)
    travel = route / 220
    slack = 40 - age - travel - np.where(kit, 5, 10)
    eta = np.exp(-travel / 3) * live
    progress = ((t["route"][:, -3] - route) / 125).clip(-1, 1)
    speed = np.linalg.norm(x[:, :, :3] - t["x"][:, -3, :, :3], axis=2) / 125
    row = np.arange(len(x))[:, None]
    count = sides(live).sum(2)
    near = np.exp(-t["line"][:, -1] / 400)
    friend = live[:, None, :] & (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    foe = live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    prox = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 700)
    ally = (friend * prox).max(2)
    enemy = (foe * prox).max(2)
    gun_ready = np.where(ready, 1, 0.3) * np.where(busy, 0.25, 1)
    vulnerable = 1 + 0.5 * (hp < 0.45) + 0.3 * (x[:, :, 6] == 0) + 0.4 * busy
    rank = (slack[:, :, None] < slack[:, None, :]) & friend
    sole = (~rank.any(2)) & (slack > 0) & live
    active = (slack > 0) & live
    rush = progress + 0.3 * speed

    def stack(*vals):
        return np.stack(vals, axis=2).astype(float) * live[:, :, None]

    state = stack(
        hp,
        x[:, :, 6] / 100,
        gear,
        kit,
        busy,
        ready,
        blind,
        eta,
        near,
        progress,
        speed,
        ally,
        enemy,
        sole,
        active,
        (rank.sum(2) == 0),
        ((t["angle"] < 20) & foe).any(2),
        x[:, :, 10] > 0,
    )
    recent = t["cues"][:, -1, :, :5].clip(0, 3) / 2
    old = t["cues"][:, 0, :, :5].clip(0, 3) / 2
    perm = roll(live)

    def metrics(w):
        # Axes CT player, T player, CT candidate location, T candidate location.
        # Favor readiness, low-health victims and one-way windows. Current
        # orientation and readiness held fixed across all candidate locations.
        aw = w[:, 5:, None, :, None]
        bw = w[:, None, :5, None, :]
        c = lines[..., 2] * gun_ready[:, 5:, None, None, None]
        b = lines[..., 3] * gun_ready[:, None, :5, None, None]
        ct = c * vulnerable[:, None, :5, None, None]
        ts = b * vulnerable[:, 5:, None, None, None]

        def reduce(v):
            return (v * aw * bw).sum((3, 4))

        def side(v, other, axis):
            danger = reduce(v)
            first = reduce(v / (1 + 3 * other))
            opening = reduce(lines[..., 1])
            # Two aggressors can see the SAME victim position. Integrate
            # attacker paths independently, retain the victim coordinate.
            if axis == 1:
                shots = (v * aw).sum(3)
                own = w[:, :5]
            else:
                shots = (v * bw).sum(4)
                own = w[:, 5:]
            contest = np.sort(shots, axis=axis)
            second = np.take(contest, -2, axis=axis)
            return [opening.max(axis), danger.max(axis), first.max(axis), first.sum(axis) / 2, (second * own).sum(2)]

        risk = [np.concatenate(p, axis=1) for p in zip(side(ct, ts, 1), side(ts, ct, 2), strict=True)]
        outgoing = np.c_[reduce(ts / (1 + 3 * ct)).max(1), reduce(ct / (1 + 3 * ts)).max(2)]
        return stack(*risk, outgoing, outgoing - risk[2], risk[2] * eta, risk[2] * rush) * 2

    direct = metrics(weights["here"])
    motion = metrics(weights["route"])
    raw = np.concatenate([state, recent, direct], 2)
    models = {"static": raw}
    for key in ("route", "flat", "reverse", "move_t", "move_ct"):
        extra = motion if key == "route" else metrics(weights[key])
        models[key] = np.concatenate([raw, extra], 2)
    models["peer"] = np.concatenate([raw, motion[row, perm]], 2)
    models["stale"] = np.concatenate([state, old, direct, motion], 2)
    models["no_steps"] = np.concatenate([state, recent[:, :, [0, 2, 3]], direct, motion], 2)
    models["no_guns"] = np.concatenate([state, recent[:, :, [1, 2, 4]], direct, motion], 2)
    models["shifted"] = np.concatenate([state, recent[row, perm], direct, motion], 2)
    models["nocue"] = np.concatenate([state, direct, motion], 2)
    models["nobias"] = np.concatenate([raw, motion[:, :, [0, 1]]], 2)

    def pool(m):
        return sides(m * live).sum(2)

    def top(m):
        return sides(m * live).max(2)

    # Clock and roster core, plus who can still get to the objective.
    budget = np.where(live[:, 5:], slack[:, 5:], -100).max(1)
    core = np.c_[
        np.ones(len(x)),
        count,
        count[:, 1] - count[:, 0],
        pool(hp),
        pool(gear),
        pool(kit)[:, 1],
        busy.any(1),
        age / 10,
        (age - 15).clip(min=0) / 10,
        budget.clip(-10, 10) / 5,
        active[:, 5:].sum(1),
        top(eta),
        pool(eta),
        top(near),
        pool(near),
        top(enemy),
        pool(progress),
        top(progress),
        pool(speed),
        top(speed),
        pool(ally),
        top(ally),
        pool(ready),
        pool(blind),
        np.where(live[:, 5:], rush[:, 5:], 100).min(1),
        top(eta * (1 + rush)),
        (pool(eta)[:, 1] - pool(eta)[:, 0]) * (age[:, 0] / 20),
    ]
    # Review the consequence of losing a specific player. Last kit,
    # remaining feasible defuser and fastest approach only use current state.
    signed = np.where(np.arange(10) < 5, 1, -1)
    last = repeat(count) == 1
    lone_kit = kit & (repeat(pool(kit)) == 1)
    lone_budget = active & (repeat(pool(active)) == 1)
    best = np.where(friend, eta[:, None, :], 0).max(2)
    loss = (eta - best).clip(min=0)
    delta = stack(
        live, last, near, loss, hp, gear, lone_kit, lone_budget, busy, progress, enemy, motion[:, :, 2], motion[:, :, 5]
    )
    impact = np.zeros((len(x), 11, delta.shape[2] + 2))
    impact[:, :10, :2] = np.stack([np.arange(10) < 5, np.arange(10) >= 5], axis=1)
    impact[:, :10, 2:] = delta * signed[None, :, None]
    assert all(np.isfinite(m).all() for m in [core, impact, *models.values()])
    return core, models, impact


def groups(d, r):
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for lst in folds.values():
        assert np.all(np.sum([te for _, te in lst], axis=0) == 1)
    return g, folds


def logit(x, y, test, reg=120):
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.12)
    a = np.ascontiguousarray(np.c_[np.ones(len(x)), (x - mu) / sd], dtype=float)

    def loss(beta):
        u = a @ beta
        penalty = beta * reg
        penalty[0] = 0
        return np.logaddexp(0, u).sum() - u @ y + 0.5 * beta @ penalty, a.T @ (expit(u) - y) + penalty

    res = minimize(loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-8, "maxiter": 150})
    assert res.success
    return expit(res.x[0] + ((test - mu) / sd) @ res.x[1:])


def pool(live, x):
    sums = sides(x * live[:, :, None]).sum(2)
    peaks = sides(x * live[:, :, None]).max(2)
    return np.c_[sums.reshape(len(x), -1), peaks.reshape(len(x), -1)]


def competing(t, z, core, models, g, folds):
    live = t["live"]
    count = sides(live).sum(2)
    a, i = np.where(live)
    y = z["first"][:, :10]
    late = y & (z["shot"][:, None] >= 64)
    yi = np.c_[sides(y).sum(2), sides(late).sum(2)]
    uniform = live / repeat(count)
    ok = repeat(yi[:, :2]) > 0
    out = {s: {} for s in folds}
    for key, m in models.items():
        x = np.c_[core, pool(live, m[:, :, 18:])]
        center = np.c_[np.ones(len(a)), m[a, i] - repeat(sides(m * live[:, :, None]).sum(2) / count[:, :, None])[a, i]]
        rate = ridge(x, yi, t["r"] >= 0, g, folds, 45, True)
        actor = ridge(center, (y - uniform)[a, i, None], ok[a, i], g[a], folds, 25, True)
        conditional = ridge(x, yi[:, 0, None], y.any(1), g, folds, 60, True)
        dead = ridge(np.c_[core[a], m[a, i]], z["dead"][a, i, None], a >= 0, g[a], folds, 45, True)
        # Training-only conditionals on an immediate exchange. Both
        # paths are integrated prospectively, including all short rounds.
        fast = z["shot"] < 64
        timing = ridge(x, fast[:, None], t["r"] >= 0, g, folds, 55, True)
        early = ridge(x, yi[:, :2], fast, g, folds, 55, True)
        delayed = ridge(x, yi[:, :2], ~fast, g, folds, 55, True)
        for split in folds:
            exposure = rate[split]
            p = uniform.copy()
            p[a, i] = (p[a, i] + actor[split][:, 0]).clip(0.005, 1)
            p /= repeat(sides(p).sum(2))

            def joint(q, p=p):
                q = q.clip(0.005, 0.995)
                q = q / q.sum(1, keepdims=True).clip(min=1)
                return np.c_[p * repeat(q), 1 - q.sum(1)]

            ef = timing[split].clip(0.001, 0.999)
            fast_prob = joint(early[split])
            late_prob = joint(delayed[split])
            forecast = ef * fast_prob + (1 - ef) * late_prob
            assert np.allclose(forecast.sum(1), 1)
            assert not forecast[:, :10][~live].any()
            warn = (1 - ef) * late_prob
            warn[:, -1] += ef[:, 0]
            direction = conditional[split].clip(0.005, 0.995)
            prob = exposure[:, :2].sum(1, keepdims=True).clip(0.01, 0.99)
            out[split][key] = dict(
                first=joint(exposure[:, :2]),
                clean=joint(exposure[:, 2:]),
                factor=joint(prob * np.c_[direction, 1 - direction]),
                identity=p,
                mixture=forecast,
                warning=warn,
                gun=ef[:, 0],
                fast=fast_prob,
                delayed=late_prob,
                death=dead[split][:, 0].clip(0.001, 0.999),
            )
    return out


def wins(t, z, core, models, impact, g, folds, pred):
    live = t["live"]
    # Information-equivalent direct model sees pooled role losses in
    # addition to static and projected geometry.
    raw = np.c_[core[:, 1:], pool(live, models["route"][:, :, 18:]), pool(live, np.abs(impact[:, :10, 2:]))]
    small = core[:, 1:]
    target = z["win"].astype(float)
    obs = z["first"].argmax(1)
    y = impact[np.arange(len(obs)), obs]
    side = impact[:, :, :4]
    result = {}
    for split, lst in folds.items():
        all_role = np.zeros((len(obs), 11))
        side_only = np.zeros_like(all_role)
        by_time = np.zeros((len(obs), 2, 11))
        simple = np.zeros(len(obs))
        direct = np.zeros(len(obs))
        for tr, te in lst:
            train = tr[g]
            test = te[g]
            train_x = raw[train]
            x = raw[test]
            simple[test] = logit(small[train], target[train], small[test])
            direct[test] = logit(train_x, target[train], x)
            for basis, dest in ((impact, all_role), (side, side_only)):
                future = np.c_[np.repeat(x, 11, axis=0), basis[test].reshape(-1, basis.shape[2])]
                design = np.c_[train_x, y[train, : basis.shape[2]]]
                dest[test] = logit(design, target[train], future).reshape(-1, 11)
            # Prediction branches use only fixed labels from training.
            fire = (z["shot"][train] < 64).astype(float)[:, None]
            known = y[train, :4]
            xt = np.c_[train_x, known, fire, known * fire]
            for flag in (0, 1):
                b = side[test].reshape(-1, 4)
                branch = np.c_[np.repeat(x, 11, axis=0), b, np.full(len(b), flag), b * flag]
                by_time[test, flag] = logit(xt, target[train], branch).reshape(-1, 11)
        out = dict(simple=simple, direct=direct)
        route = pred[split]["route"]["first"]
        probs = {k: pred[split][k]["first"] for k in ("static", "route", "reverse", "flat", "peer", "nocue", "stale")}
        probs["factor"] = pred[split]["route"]["factor"]
        probs["uniform"] = np.c_[live * repeat(sides(route[:, :10]).sum(2) / sides(live).sum(2)), route[:, -1]]
        for k, p in probs.items():
            out[k] = (p * all_role).sum(1)
        out["side"] = (route * side_only).sum(1)
        for key in ("route", "static", "flat", "reverse", "nocue"):
            e = pred[split][key]
            q = e["gun"]
            out["time_" + key] = q * (e["fast"] * by_time[:, 1]).sum(1) + (1 - q) * (e["delayed"] * by_time[:, 0]).sum(
                1
            )
        out["mix_side"] = (pred[split]["route"]["mixture"] * side_only).sum(1)
        result[split] = out
        print("wins", split, flush=True)
    return result


def main():
    d, t, z = load()
    core, models, impact = inputs(d, t)
    g, folds = groups(d, t["r"])
    pred = competing(t, z, core, models, g, folds)
    print("scored hazards", flush=True)
    final = wins(t, z, core, models, impact, g, folds, pred)
    report(d, t, z, pred, final)


def report(d, t, z, pred, final):
    r = t["r"]
    rows = []
    live = t["live"]
    count = sides(live).sum(2)
    event = z["first"][:, :10].any(1)
    late = event & (z["shot"] >= 64)
    actual = z["first"].argmax(1)
    free = live[:, 5:, None] & live[:, None, :5] & t["wall"][:, 5:, :5] & ~t["smoke"][:, 5:, :5]
    quiet = (~free.any((1, 2))) & (~t["cues"][:, -1, :, 0].any(1))
    small = t["age"] == 3
    shortage = (count == 1).any(1)
    balanced = count[:, 0] == count[:, 1]
    ix = np.arange(len(r))
    contested = event & (count[ix, np.minimum(actual // 5, 1)] >= 2)

    def compare(split, target, name, group, truth, prob, base, mask, index=r):
        def err(p):
            return ((p[mask] - truth[mask]) ** 2).reshape(mask.sum(), -1).sum(1)

        val = err(prob)
        row = dict(
            split=split,
            target=target,
            model=name,
            group=group,
            n=len(val),
            brier=val.mean(),
            **bootstrap(d, index[mask])(err(base) - val),
        )
        if prob.ndim == 1:
            row.update(rate=truth[mask].mean(), pred=prob[mask].mean())
        else:
            risk = prob[mask, :10]
            true = truth[mask, :10]
            row.update(
                top=true[np.arange(len(true)), risk.argmax(1)].sum() / max(1, true.sum()),
                rate=true.sum(1).mean(),
                pred=risk.sum(1).mean(),
            )
        rows.append(row)

    for split, scores in final.items():
        for group, mask in dict(
            all=ix >= 0, first=small, quiet=quiet, short=shortage, two_plus=~shortage, even=balanced
        ).items():
            for name, p in scores.items():
                if (group != "all" or split != "strict") and name not in ("direct", "route", "time_route", "side"):
                    continue
                compare(split, "ct_win", name, group, z["win"], p, scores["direct"], mask)
        for ref in ("side", "static", "uniform"):
            compare(split, "ct_win", "route_vs_" + ref, "all", z["win"], scores["route"], scores[ref], ix >= 0)
    a, i = np.where(live)
    roles = z["first"][:, :10]
    labels = dict(first=z["first"], clean=np.c_[roles & late[:, None], ~late], death=z["dead"][a, i], factor=z["first"])
    labels.update(mixture=z["first"], warning=labels["clean"], gun=(z["shot"] < 64))
    masks = dict(all=ix >= 0, quiet=quiet, first=small, at_least_two=~shortage)
    for split, pool_now in pred.items():
        for key, label in labels.items():
            for name, p in pool_now.items():
                if split != "strict" and name != "route":
                    continue
                for group, mask in masks.items():
                    if group != "all" and name not in ("route", "static"):
                        continue
                    if key in ("gun", "mixture", "warning") and name not in (
                        "route",
                        "static",
                        "flat",
                        "reverse",
                        "nocue",
                    ):
                        continue
                    if key == "factor" and name != "route":
                        continue
                    compare(
                        split,
                        key,
                        name,
                        group,
                        label,
                        p[key],
                        pool_now["static"][key],
                        mask[a] if key == "death" else mask,
                        r[a] if key == "death" else r,
                    )
        for name, p in pool_now.items():
            if split != "strict" and name != "route":
                continue
            role_idx = np.minimum(actual // 5, 1)
            truth = sides(roles)[ix, role_idx]
            prob = sides(p["identity"])[ix, role_idx]
            base = sides(pool_now["static"]["identity"])[ix, role_idx]
            compare(split, "actor", name, "contested", truth, prob, base, contested)
        for name, ref in (("warning", "clean"), ("mixture", "first")):
            compare(
                split,
                name,
                "integrate_vs_direct",
                "all",
                labels[name],
                pool_now["route"][name],
                pool_now["route"][ref],
                ix >= 0,
            )
        for key in ("first", "clean", "warning", "gun", "death"):
            if key in ("gun", "death", "warning") and split != "strict":
                continue
            for alt in ("reverse", "peer", "flat", "nocue", "nobias", "stale", "shifted", "no_steps", "no_guns"):
                compare(
                    split,
                    key,
                    "route_vs_" + alt,
                    "all",
                    labels[key],
                    pool_now["route"][key],
                    pool_now[alt][key],
                    a >= 0 if key == "death" else ix >= 0,
                    r[a] if key == "death" else r,
                )

        for name in ("route", "static"):
            for key, mask, cuts in (
                ("first", ix >= 0, (0.15, 0.25, 0.4)),
                ("clean", quiet, (0.08, 0.12, 0.18)),
                ("warning", quiet, (0.08, 0.12, 0.18)),
            ):
                p = pool_now[name][key][:, :10]
                score = p.max(1)
                j = p.argmax(1)
                for cut in cuts:
                    h = first(r, t["tick"], score, mask & (score >= cut))
                    if not len(h):
                        continue
                    hit = labels[key][h, j[h]]
                    clean = hit & late[h]
                    side = j[h] // 5 == actual[h] // 5
                    rows.append(
                        dict(
                            split=split,
                            target="alert_" + key,
                            model=name,
                            group="quiet" if key in ("clean", "warning") else "all",
                            n=len(h),
                            cut=cut,
                            pred=score[h].mean(),
                            rate=hit.mean(),
                            hits=hit.sum(),
                            late=clean.sum(),
                            trade=(hit & (z["trade"][h] < 999)).sum(),
                            lead=np.median(z["lag"][h][hit]) / 64 if hit.any() else np.nan,
                            lost=(hit & (z["win"][h] != (j[h] >= 5))).sum(),
                            too_soon=(event[h] & ~late[h] & ~labels[key][h, :10].any(1)).sum(),
                            none=(~event[h]).sum(),
                            wrong_team=(~side & labels[key][h, :10].any(1)).sum(),
                            wrong_actor=(side & ~hit & labels[key][h, :10].any(1)).sum(),
                            **bootstrap(d, r[h])(hit - score[h]),
                        )
                    )
                    if (
                        split == "strict"
                        and name == "route"
                        and ((key in ("warning", "clean") and cut == 0.12) or (key == "first" and cut == 0.25))
                    ):
                        for m in (clean & (z["trade"][h] == 999), hit & (z["trade"][h] < 999), ~event[h]):
                            if m.any():
                                q = h[m]
                                k = q[score[q].argmax()]
                                v = d.iloc[r[k]]
                                print(
                                    key,
                                    v.event,
                                    v.pair,
                                    v["map"],
                                    v["round"],
                                    t["tick"][k],
                                    t["age"][k],
                                    j[k] + 1,
                                    round(score[k], 3),
                                    z["shot"][k],
                                    z["lag"][k],
                                    z["trade"][k],
                                    z["win"][k],
                                )
    pd.DataFrame(rows).to_csv(OUT / "anorthiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

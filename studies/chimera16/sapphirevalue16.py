"""Sapphire. Does a previous-round player edge predict finishing a contact?

Primary strict development Brier on personal gun conversion given a
unique first opposing firearm HP target within 192 ticks after an
active kill. Compare individual + team form against team alone. This
is a conditional diagnostic on future contacts. At inference, tilt ALL
possible target branches, not just realized ones. Also evaluate the
unconditional probability of personal conversion for each live shooter,
and T-win changes with exactly Orchid's role values held fixed.

Resource-adjusted net gun HP in already completed rounds, same demo
and side block, shrunk by five neutral rounds as in Ruby. Fit all
coefficients in legal outer training only. In training contacts, predict
personal conversion with direct phase, score, equipment, geometry, prior
pulse and current roster controls. One partial ridge logistic update
learns the signs of attacking team form and of shooter and opponent
within-team deviations. Add half each fitted form contribution to
Nectar Chain log odds, preserving the HP target probability and the
conditional outcome mix within each conversion class. Team removes
both personal terms from that adjustment, keeping the team term fixed.
Nectar and Orchid forecasts enter only held evaluation. Other players'
conversion probabilities are separate marginals. There is no claim of
a coherent joint law, or that a player knew a target's position.

Rotate reassigns both individual roles cyclically within team keeping
the team term fixed, Lag skips the immediately preceding round, and
Across uses full demo history across side switches with the same
coefficients. Shooter and Target retain only one personal contribution.
Distinct keeps the earliest eligible conditional clock per actual
shooter-target pair per round. Instant labels first damage and personal
gun kill on one tick, Others is the complement, Delayed means first
damage 64+ ticks after the observed kill. None of these subsets are
known at the forecast. Contact is a second, exploratory model for
an actor's probability of a unique first opposing HP target in three
seconds. Both adjusts conversion and contact, holding target mix fixed.
Occurrence adjusts contact only. Both_team and Both_rotate ablate the
personal contributions in both updates. Shooter task is unconditional
personal conversion including zero contact as no conversion.

Prospective transfers the frozen post-kill form coefficients to fresh
preplant gun hits, both participants alive at impact, unique source
and no firearm injury to the victim for 64 ticks. Fit a separate direct
logit on the permitted training injuries. Fresh hits use the actual
damage and current geometry and target a subsequent kill by that shooter
against that victim with a gun in +1..192 ticks. No later activity is
required to issue the forecast. First retains the first eligible such
injury per round. Opening is first eligible 5v4 per round. Series intervals condition on
forecasts over repeated development data, not independent confirmation.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import OUT, evaluate, first, groups, load, observed, panel, predictors, read
from rubyvalue16 import basefit, setup
from scipy.special import expit


def context(z, obs, age, block):
    r, i, k = np.where(obs.sum(3) > 0)
    j = 5 * (i < 5) + k
    target = obs[r, i, k, 4:].sum(1)
    x = z["x"][:, 1]
    live = x[:, :, 5] > 0
    assert (live[r, i] & live[r, j]).all()
    gun = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    ready = z["geom"][:, 1, :, :, 6] * gun[:, :, None] * live[:, :, None]

    def own(p):
        state = x[r, p]
        return np.c_[
            state[:, 5:8],
            state[:, 8].clip(0, 30),
            state[:, 9],
            gun[r, p],
            z["pulse"][r, 0, p, :],
            ready[r, :, p].sum(1),
            z["i"][r] == p,
            live.reshape(-1, 2, 5).sum(2)[r, p // 5],
        ]

    g = z["geom"][:, 1]
    dist = np.linalg.norm(x[r, i, :3] - x[r, j, :3], axis=1)
    side = np.where(i < 5, 1.0, -1.0)
    score = age[r]
    control = np.c_[
        own(i),
        own(j),
        g[r, i, j],
        g[r, j, i],
        dist,
        side,
        score,
        side[:, None] * score[:, [0, 1]],
        side * (score[:, 6] - score[:, 7]),
        side[:, None] * z["sign"][r, None] * block[r],
        z["plant"][r],
    ]
    assert np.isfinite(control).all()
    a, b = np.where(live & z["active"][:, None])
    foe = (np.arange(10) // 5 != b[:, None] // 5) & live[a]
    assert foe.any(1).all()
    ranges = np.linalg.norm(x[a, b, None, :3] - x[a, :, :3], axis=2)
    side = np.where(b < 5, 1.0, -1.0)
    geometry = (g[a, b, :] * foe[:, :, None]).max(1)
    compact = np.c_[
        x[a, b, 5:8],
        gun[a, b],
        z["pulse"][a, 0, b][:, [0, 2, 3, 5, 6, 9]],
        z["i"][a] == b,
        live[a].sum(1),
        foe.sum(1),
        geometry[:, [0, 3, 4, 6]],
        (ready[a, :, b] * foe).max(1),
        np.exp(-np.where(foe, ranges, np.inf).min(1) / 700),
        side,
        side * age[a, 0],
        side * (age[a, 6] - age[a, 7]),
        z["plant"][a],
    ]
    return r, i, j, target, control, (a, b, compact, obs[a, b].sum((1, 2)))


def credit(z, x, obs, use, v):
    won = np.where(z["sign"] > 0, z["frame"].win, 1 - z["frame"].win)
    m, h, beta, p, w, lhs = basefit(x, use, won)
    f = obs[use].reshape(len(h), -1)
    scale = f.std(0).clip(0.08)
    f = f / scale
    projection = np.linalg.solve(lhs, h.T @ (w[:, None] * f))
    centered = f - h @ projection
    ridge = np.eye(f.shape[1]) * 100
    effect = np.linalg.solve(centered.T @ (w[:, None] * centered) + ridge, centered.T @ (won[use] - p))
    q = expit(m[v] @ beta)
    factor = 0.5 * z["sign"][v] * q * (1 - q)
    return factor[:, None] * (effect / scale), factor * (m[v] @ projection @ effect)


def apply(p, delta):
    # Broadcast over the final six competing HP outcomes. Use a
    # conditional denominator rather than clipping rare target mass.
    mass = p.sum(3)
    positive = p[:, :, :, 4:].sum(3)
    rate = np.divide(positive, mass, out=np.zeros_like(mass), where=mass > 0)
    odds = np.exp(delta)
    weight = 1 + rate * (odds - 1)
    out = p / weight[:, :, :, None]
    out[:, :, :, 4:] *= odds[:, :, :, None]
    np.testing.assert_allclose(out.sum(3), mass, atol=1e-11, rtol=1e-8)
    return out


def impact_sample(frame):
    # Independent prospective landmark. Only the impact pose and
    # preceding 0.5 seconds, including newly inflicted damage.
    from history16 import development

    with np.load(OUT / "refugegrid-local.npz") as g:
        r, t, i, j, dmg, start = [g[k] for k in ("r", "tick", "i", "j", "dmg", "start")]
        prev, x = g["x"][:, [1, 5]].transpose(1, 0, 2, 3)
    a = np.arange(len(r))
    alive = x[:, :, 5] > 0
    ok = alive[a, i] & alive[a, j]
    r, t, i, j, dmg, start, x, prev, alive = [v[ok] for v in (r, t, i, j, dmg, start, x, prev, alive)]
    a = np.arange(len(r))
    d = development()[0]
    keys = ["series", "demo", "round"]
    index = pd.MultiIndex.from_frame(frame[keys])
    rid = index.get_indexer(pd.MultiIndex.from_frame(d.iloc[r][keys]))
    assert (rid >= 0).all()
    hp = x[:, :, 5]
    dist = np.linalg.norm(x[a, j, :3] - x[a, i, :3], axis=1)

    def details(person, opponent):
        loc = x[a, person]
        diff = x[a, opponent, :3] - loc[:, :3]
        heading = np.arctan2(diff[:, 1], diff[:, 0])
        error = abs((heading - np.radians(loc[:, 3]) + np.pi) % (2 * np.pi) - np.pi)
        ally = alive & (np.arange(10) // 5 == person[:, None] // 5) & (np.arange(10) != person[:, None])
        spread = np.linalg.norm(x[:, :, :3] - x[a, opponent, None, :3], axis=2)
        return np.c_[
            loc[:, 5:12],
            loc[:, 14],
            np.exp(-error * 10),
            np.exp(-error),
            np.linalg.norm(loc[:, :3] - prev[a, person, :3], axis=1),
            ally.sum(1),
            (ally * hp).sum(1),
            (ally * np.exp(-spread / 500)).max(1),
        ]

    control = np.c_[details(i, j), details(j, i), dmg, t - start, i < 5, dist, np.exp(-dist / 500), hp[a, j] <= 25]
    events = np.load(OUT / "popfire-local.npz")["events"]
    death = events[(events[:, 5] == 1) & (events[:, 4] == 1)]
    label = np.zeros(len(r), bool)
    lo, hi = np.searchsorted(death[:, 0], [r, r + 1])
    for k in a:
        hit = death[lo[k] : hi[k]]
        dt = hit[:, 1] - t[k]
        label[k] = ((dt > 0) & (dt <= 192) & (hit[:, 2] == i[k]) & (hit[:, 3] == j[k])).any()
    return rid, i, j, control, label, t


def fit_panel(s, z, x, ix, data, ct, role, impact, output):
    frame, inv, net, basis, _, _, lagged, _, flags = data
    r, i, j, target, control, more = ct
    actor, slot, measures, contact = more
    actions = {k: np.zeros((len(ix), 10)) for k in ["both", "both_team", "both_rotate", "occurrence"]}
    n = len(ix)
    shifts = {k: np.zeros((n, 10, 5)) for k in ["team", "form", "rotate", "lag", "across", "shooter", "target"]}
    price = np.zeros((n, 24))
    offset = np.zeros(n)
    marked = np.zeros(n)
    prices = []
    rid, att, vic, body, truth, tick = impact
    alert = {k: np.full(len(rid), np.nan) for k in ["base", "team", "form", "rotate", "across"]}
    for train, test in zip(*flags[s], strict=True):
        assert not set(frame.series[train]) & set(frame.series[test])
        use = train[inv] & z["active"]

        keep = test[inv[ix]]
        if not keep.any():
            continue
        marked[keep] += 1
        v = ix[keep]
        price[keep], offset[keep] = credit(z, x, role, use, v)
        h = basis[train].reshape(-1, basis.shape[2])
        b = np.linalg.solve(h.T @ h + np.eye(h.shape[1]) * 5, h.T @ net[train].ravel())
        current = lagged["side"] @ np.r_[1, -b]

        def center(val):
            mean = val.reshape(-1, 2, 5).mean(2)
            return mean, val - mean.repeat(5, 1)

        mean, form = center(current)
        eligible = use[r]
        _, m, _, prob, w, lhs = basefit(control, eligible, target)
        a = inv[r]
        team = mean[a, i // 5] - mean[a, j // 5]
        hist = np.c_[team, form[a, i], form[a, j]][eligible]
        sd = hist.std(0).clip(0.05)
        v0 = hist / sd
        proj = np.linalg.solve(lhs, m.T @ (w[:, None] * v0))
        residual = v0 - m @ proj
        beta = np.linalg.solve(
            residual.T @ (w[:, None] * residual) + np.eye(3) * 500, residual.T @ (target[eligible] - prob)
        )
        prices.append(beta)
        coef = beta * 0.5 / sd
        player = np.arange(10)[:, None]
        rival = 5 * (player < 5) + np.arange(5)
        l = inv[v, None, None]
        for name, history in [
            ("form", current),
            ("rotate", np.roll(current.reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)),
            ("lag", lagged["side_lag"] @ np.r_[1, -b]),
            ("across", lagged["form"] @ np.r_[1, -b]),
        ]:
            avg, d = center(history)
            common = coef[0] * (avg[l, player // 5] - avg[l, rival // 5])
            shooter = coef[1] * d[l, player]
            enemy = coef[2] * d[l, rival]
            shifts[name][keep] = common + shooter + enemy
            if name == "form":
                shifts["team"][keep] = common
                shifts["shooter"][keep] = common + shooter
                shifts["target"][keep] = common + enemy
        # Freeze the conditional post-kill form prices. Shift only
        # held damage forecasts. The baseline uses actual contact data.
        tr, te = train[rid], test[rid]
        m, _, beta, _, _, _ = basefit(body, tr, truth.astype(float))
        risk = m[te] @ beta
        alert["base"][te] = expit(risk)
        u = rid[te]
        left = att[te]
        right = vic[te]
        for key, history in [("form", current), ("across", lagged["form"] @ np.r_[1, -b])]:
            avg, dev = center(history)
            team = coef[0] * (avg[u, left // 5] - avg[u, right // 5])
            delta = coef[1] * dev[u, left] + coef[2] * dev[u, right]
            alert[key][te] = expit(risk + team + delta)
            if key == "form":
                wrong = np.roll(dev.reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
                alert["rotate"][te] = expit(risk + team + coef[1] * wrong[u, left] + coef[2] * wrong[u, right])
                alert["team"][te] = expit(risk + team)
        # Exploratory stage. Reprice the chance of making contact,
        # keeping the rival distribution fixed conditional on contact.
        live = use[actor]
        _, a, _, p, w, lhs = basefit(measures, live, contact)
        ri = inv[actor]
        common = mean[ri, slot // 5] - mean[ri, 1 - slot // 5]
        f = np.c_[common, form[ri, slot]][live]
        std = f.std(0).clip(0.05)
        d = f / std
        rem = d - a @ np.linalg.solve(lhs, a.T @ (w[:, None] * d))
        slope = np.linalg.solve(rem.T @ (w[:, None] * rem) + np.eye(2) * 500, rem.T @ (contact[live] - p))
        c = slope * 0.5 / std
        rows = inv[v]
        side = np.arange(10) // 5
        team = c[0] * (mean[rows[:, None], side] - mean[rows[:, None], 1 - side])
        player = c[1] * form[rows]
        actions["both"][keep] = team + player
        actions["both_team"][keep] = team
        actions["both_rotate"][keep] = team + np.roll(player.reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
        actions["occurrence"][keep] = team + player
    np.testing.assert_array_equal(marked, 1)
    print(s, "per-SD team, shooter, target", np.mean(prices, axis=0), flush=True)
    ids = np.flatnonzero(flags[s][1][:, rid].any(0))
    first_ids = ids[first(rid[ids], tick[ids], -ids)]
    for label, k in [("all", ids), ("first", first_ids)]:
        bank = {name: val[k] for name, val in alert.items()}
        assert all(np.isfinite(p).all() for p in bank.values())
        evaluate(
            output,
            s,
            "injury",
            label,
            frame.iloc[rid[k]].reset_index(drop=True),
            truth[k].astype(float),
            bank,
            [("team", "form"), ("base", "form"), ("rotate", "form"), ("form", "across")],
            np.ones(len(k)),
            task="prospective",
        )
    return shifts, price, offset, actions


def retrospective(z, ix, r, i, j, took):
    # Only stratify after every forecast is locked.
    events = np.load(OUT / "popfire-local.npz")["events"]
    rounds = z["r"][ix[r]]
    tick = z["tick"][ix[r]]
    enemy = 5 * (i < 5) + j
    lo, hi = np.searchsorted(events[:, 0], [rounds, rounds + 1])
    lethal = np.zeros(len(i), bool)
    lag = np.zeros(len(i), int)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        e = events[a:b]
        dt = e[:, 1] - tick[k]
        match = (dt > 0) & (dt <= 192) & (e[:, 2] == i[k]) & (e[:, 3] == enemy[k]) & (e[:, 4] == 1)
        lag[k] = dt[match & (e[:, 5] == 0) & (e[:, 6] > 0)].min()
        kill = dt[match & (e[:, 5] == 1)]
        assert bool(len(kill)) == bool(took[k])
        lethal[k] = len(kill) > 0 and kill.min() == lag[k]
    return [("instant", lethal), ("others", ~lethal), ("delayed", lag >= 64)]


def report(rows, z, s, ix, banks, obs, shifts, price, offset, actions):
    own = z["i"][ix]
    q = load(z, s, "chain", ix).astype(float)
    r, i, j = np.where(obs[ix].sum(3) > 0)
    took = obs[ix][r, i, j, 4:].sum(1)
    a, b = np.where(z["x"][ix, 1, :, 5] > 0)
    converted = obs[ix][a, b, :, 4:].sum((1, 2))
    predicted = {}
    shifts["both"] = shifts["form"]
    shifts["both_team"] = shifts["team"]
    shifts["both_rotate"] = shifts["rotate"]
    shifts["occurrence"] = np.zeros(q.shape[:3])
    for key, delta in {"chain": np.zeros(q.shape[:3]), **shifts}.items():
        p = apply(q, delta)
        if key in actions:
            odds = np.exp(actions[key])
            change = odds / (1 + q.sum((2, 3)) * (odds - 1))
            p *= change[:, :, None, None]
        f = groups(p, own).reshape(len(ix), -1)
        win = (banks["challenge"] + (price * f).sum(1) - offset).clip(0.001, 0.999)
        if key == "chain":
            np.testing.assert_allclose(win, banks["chain"], atol=1e-8)
        mass = p[r, i, j].sum(1)
        assert (mass > 0).all()
        predicted[key] = dict(
            contact=p[a, b].sum((1, 2)),
            conditional=p[r, i, j, 4:].sum(1) / mass,
            shooter=p[a, b, :, 4:].sum((1, 2)),
            win=win,
        )
    head = first(z["r"][ix], z["tick"][ix], -ix)
    opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
    frame = z["frame"].iloc[ix]
    for task, k, y in [
        ("conditional", r, took),
        ("contact", a, obs[ix][a, b].sum((1, 2))),
        ("shooter", a, converted),
        ("win", np.arange(len(ix)), frame.win.to_numpy(float)),
    ]:
        tests = [("team", "form"), ("chain", "form"), ("rotate", "form"), ("lag", "form")]
        if s == "strict":
            tests.extend((name, "form") for name in ["across", "shooter", "target"])
            tests.append(("chain", "team"))
        choices = [("both_team", "both"), ("chain", "both"), ("both_rotate", "both")]
        if task == "contact":
            tests = choices
        if task in ("shooter", "win"):
            tests += choices + [("form", "both"), ("occurrence", "both")]
        scopes = [("all", np.ones(len(k), bool)), ("opening", np.isin(k, opening))]
        if task == "conditional":
            pair = z["r"][ix[r]] * 100 + i * 5 + j
            earliest = first(pair, z["tick"][ix[r]], -r)
            scopes.append(("distinct", np.isin(np.arange(len(r)), earliest)))
            if s == "strict":
                scopes += retrospective(z, ix, r, i, j, took)
        for label, sel in scopes:
            if s != "strict" and label != "all":
                continue
            preds = {key: v[task][sel] for key, v in predicted.items()}
            n = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                label,
                frame.iloc[k[sel]].reset_index(drop=True),
                y[sel],
                preds,
                tests if label not in ["instant", "others", "delayed"] else tests[:2],
                np.ones(sel.sum()),
                task=task,
            )
            row = rows[n]
            print(
                s,
                task,
                label,
                row["n"],
                *(round(row[key], 9) for key in ["base", "score", "gain", "low", "high"]),
                flush=True,
            )


def main():
    z = read()
    raw, x = predictors(z)
    obs, loss, shot = observed(z)
    data = setup(z)
    ct = context(z, obs, data[4], data[5])
    role = groups(obs, z["i"])
    impact = impact_sample(data[0])
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
        fit = fit_panel(s, z, x, ix, data, ct, role, impact, rows)
        report(rows, z, s, ix, bank, obs, *fit)
    pd.DataFrame(rows).to_csv(OUT / "sapphirevalue.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()

"""Jasper. Does the condition of surviving teammates change conversion?

Primary, strict +16 development Brier: Vital versus Ilmenite Conversion.
Keep all 6480 friendly pauses. Forecast the same joint two-second
loss table, additionally keeping the injured player's survival flag.
For each possible friendly count and that flag, distribute survivor
probability among subsets of teammates with product odds from a
personal logistic model. A second model estimates fraction of current
HP lost among survivors. Use these conditionally expected resources
inside a win model fitted on actual survivor HP, starting gear of
survivors, remaining numbers, inferred buy classes and public plus
friendly Ledger context. Marginalize over all count and buy scenarios.
The conditional mean resource approximation precedes the sigmoid.
Never use hidden enemy telemetry at inference. Initial selection,
future outcomes and training-only supervision use the demo. See
Garnet for inherited eligibility, friendly sharing and input limits.

Credit means current value and armor attached to the slots expected
to survive, not new pickups. No_wound ignores future damage to those
survivors. Random allocates survivor mass uniformly among helpers,
Swap rotates helper odds, Anonymous treats all survivors including the
injured player as exchangeable. Earlier uses impact poses in personal
models only. All keep team counts and the price coefficients fixed.
Status uses the same allocations but trains the win prices on current
rather than remaining HP of actual survivors. Direct predicts win
without future state conditioning, given the public, movement and
economy features used by Garnet. Extended also pools the extra
personal features. Compare dynamic probability, calibration and
squared error of normalized remaining HP including zero for death,
plus death Brier on non-victims. No duration filter at round end.

Exploratory follow-up. Fit anonymous mean remaining opponent HP
under each hypothetical buy and casualty outcome. The target comes
from replay player_hurt and death events, never visible features.
Use a fractional logistic model on training cases with opposition
remaining. Multiply by each projected survivor count, including
zero when eliminated, then integrate before measuring enemy team HP
as a share of a full five-player 500 HP roster. Rival uses estimated
opposing health for win instead of friendly assignments, Joint adds
both, and Symmetric shares one coefficient on the effective friendly
minus opposing HP difference. Static drops movement and player-level
features in the rival HP projection. Earlier uses earlier activity.
All HP errors are normalized squared errors with no binary log loss.

Exploratory personal alerts name the highest-risk other teammate at
the first 20 percent crossing per side per round with at least two
eligible teammates besides the injured player. Compare probability
estimates on those same named players, not independently selected
alerts. Delay is to death, measured in ticks from the forecast.
The HP rows put MSE in the Brier column, scaling individual and
team values by 100 and 500 respectively. Death estimates are for
the next two seconds or the end of the round if sooner.

Use three inner series groups per outer fit for recalibration, never
training a meta-model on its own examples' fitted values. Vital_cal
and Count_cal adjust log odds slope and intercept. Blend allows
partial pooling around Conversion. Clocks overlap, first is per
side and round. Whole-series uncertainty fixes the predictions.
Maps can share series on different maps. Map_series excludes those
series entirely, Teams excludes test clubs and events, Strict adds
map exclusion. All refits are development data, no confirmation.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    SHORT,
    THEM,
    US,
    VALUE,
    build,
    dataset,
    events,
    expand,
    features,
    first,
    hazard,
    logistic,
    mixprob,
    report,
    rest,
    scale,
    survivors,
    update,
)
from scipy.special import expit, logit

SUB = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype("f")
N = SUB.sum(1)


def personal(t, raw, end):
    v = t["v"]
    m = len(v)
    g = t["g"]
    col = np.arange(len(g)) - t["begin"][g] + 1
    who = np.full((m, 5), -1)
    who[:, 0] = v
    who[g, col] = t["person"]
    live = who >= 0

    def dense(a, b):
        x = np.zeros((m, 5, *a.shape[1:]), "f")
        x[:, 0] = a
        x[g, col] = b
        return x

    x = dense(t["injured"], t["track"])
    hp = x[:, :, -1, 5] / 100
    gear = x[:, :, -1, 7] / 4000
    assert ((hp > 0) == live).all()
    active = raw[(raw[:, 3] >= 0) & (raw[:, 5] <= 1)]
    lo, hi = np.searchsorted(active[:, 0], [t["r"], t["r"] + 1])
    alive = live.copy()
    death_tick = np.full_like(who, 999)
    remain = hp.copy()
    rival = np.zeros(m, "f")
    for k, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, stamp, _, slot, _, kind, dmg = active[l:u].T
        dt = stamp - t["tick"][k] - 16
        keep = (dt > 0) & (dt <= 128)
        linked = (slot[:, None] == who[k]) & keep[:, None]
        alive[k] &= ~np.any(linked & (kind[:, None] == 1), axis=0)
        # Enemy totals exclusively for training labels or evaluation.
        foe = 5 * (1 - t["side"][k]) + np.arange(5)
        seen = (slot[:, None] == foe) & (dt[:, None] <= 128)
        gone = (seen & (kind[:, None] == 1)).any(0)
        residual = 100 - (seen * (dmg * (kind == 0))[:, None]).sum(0)
        assert (~gone).sum() == THEM[end[k]] and (residual[~gone] > 0).all()
        rival[k] = residual[~gone].sum() / 100
        if linked.any():
            death_tick[k] = np.where(linked & (kind[:, None] == 1), dt[:, None], 999).min(0)
        remain[k] -= (linked * (dmg * (kind == 0))[:, None]).sum(0) / 100
    remain[~alive] = 0
    np.testing.assert_array_equal(alive.sum(1), US[end])
    assert (remain[alive] > 0).all()

    def body(offset, history):
        a = x[:, :, offset]
        old = x[:, :, offset - 1]
        delta = a[:, :1, :3] - a[:, :, :3]
        gap = np.linalg.norm(delta, axis=2)
        near = np.exp(-gap / 600)
        yaw = np.deg2rad(a[:, :, 3])
        dir = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        parallel = np.cos(yaw - yaw[:, :1])
        aim = np.cos(yaw - dir) * (gap > 0)
        recent = history[:, :, 6]
        return np.stack(
            [
                a[:, :, 5] / 100,
                a[:, :, 6] / 100,
                a[:, :, 7] / 4000,
                a[:, :, 8] > 0,
                a[:, :, 9],
                a[:, :, 10],
                a[:, :, 14] > 0,
                a[:, :, 5] - old[:, :, 5],
                np.linalg.norm(a[:, :, :3] - old[:, :, :3], axis=2),
                near,
                near * aim,
                near * parallel,
                recent,
                near * recent,
                history[:, :, 0],
                history[:, :, 2],
                history[:, :, 4],
                np.broadcast_to(t["other"][:, None], near.shape),
                np.broadcast_to(np.arange(5) == 0, near.shape),
            ],
            axis=2,
        ).astype("f")

    now = body(-1, dense(t["vnow"], t["now"]))
    old = body(-2, dense(t["victim"], t["old"]))
    rotated = np.zeros((m, 5), int)
    rotated[g, col] = col[t["wrong"]]
    credit = np.stack([hp - 0.75, gear - 0.75, (x[:, :, -1, 6] > 0).astype("f") - 0.75], 2) * live[:, :, None]
    return dict(
        rival=rival,
        death_tick=death_tick,
        now=now,
        old=old,
        live=live,
        hp=hp,
        remain=remain,
        alive=alive,
        credit=credit,
        rotated=rotated,
    )


def allocate(scores, live):
    # Axis 1 means victim survives (0) or dies (1).
    odds = scores[:, 1:] @ SUB.T
    allowed = (~live[:, 1:]).astype("f") @ SUB.T == 0
    valid = allowed[:, None, :] & (np.arange(5)[:, None] == N)
    w = np.exp(np.clip(odds, -25, 25))[:, None, :] * valid
    w /= w.sum(2, keepdims=True).clip(1e-20)
    a = w @ SUB
    p = np.zeros((len(scores), 2, 6, 5))
    p[:, 0, 1:, 0] = 1
    p[:, 0, 1:, 1:] = a
    p[:, 1, :5, 1:] = a
    return p


def players(person, tr, te, outer):
    live = person["live"]
    take = live & tr[:, None]
    friend = take.copy()
    friend[:, 0] = False
    survive = person["alive"] & take
    transform = scale(person["now"], take)
    prog = logistic(transform(person["now"][friend]), person["alive"][friend].astype("f"))
    y = 1 - person["remain"][survive] / person["hp"][survive]
    damage = logistic(transform(person["now"][survive]), y)
    live = live[te]

    def estimate(key):
        body = person[key][te]
        a = transform(body.reshape(-1, body.shape[-1]))
        return (a @ prog).reshape(live.shape), expit(a @ damage).reshape(live.shape)

    odds, loss = estimate("now")
    w = allocate(odds, live)
    allocation = dict(vital=(w, loss))
    if outer:
        old, previous = estimate("old")
        switch = np.take_along_axis(odds, person["rotated"][te], axis=1)
        unif = allocate(odds * 0, live)
        anon = np.broadcast_to(
            live[:, None, None, :] * np.arange(6)[None, None, :, None] / live.sum(1)[:, None, None, None], w.shape
        )
        allocation.update(
            random=(unif, loss),
            anonymous=(anon, loss),
            swap=(allocate(switch, live), loss),
            no_wound=(w, loss * 0),
            earlier=(allocate(old, live), previous),
        )
    return allocation


def project(z, tr, te, outer=False):
    x, public, moves, y, buy, fate, initial, code, end, person, old = z
    q = buy[tr]
    transform = scale(public, tr)
    xr = transform(public[tr])
    w = np.stack([logistic(xr, 1 - q[:, 0]), logistic(xr, q[:, 2])], 1)
    high, low = np.sort(expit(transform(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    mat = scale(x, tr)
    extra = scale(moves, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    a = np.c_[lhs, extra(moves[tr])[:, 1:]]
    v = np.c_[rhs, extra(moves[te])[:, 1:]]
    states = (fate[tr, 0] * 3 + fate[tr, 1] + fate[tr, 2]).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, q, fate[tr], states, x[te, 1])
    mass, _ = mixprob(a, v, q, b, fate[tr])
    prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
    law = expand(code[tr])
    score, _ = hazard(a, v, q, branch, initial[tr], code[tr])
    score *= POSSIBLE[initial[te], None, :]
    full = np.zeros((len(v), 3, 2, 36))
    for k in np.unique(initial[te]):
        ids = initial[te] == k
        for d, h in enumerate((slice(0, 9), slice(9, 18))):
            full[ids, :, d] = prob[ids, :, h] @ SHORT[k, h] + (prob[ids, :, h] * score[ids, :, h]) @ (
                law[k, h] - SHORT[k, h]
            )
    np.testing.assert_allclose(full.sum((1, 2, 3)), 1, atol=1e-5)
    pm = full.sum(1).reshape(len(v), 2, 6, 6).sum(3)
    active = person["alive"][tr]
    known = person["credit"][tr]
    hp = person["hp"][te]
    y0 = y[tr]
    base = np.c_[lhs, 4 * q, VALUE[end[tr]]]

    def prices(w):
        n = lhs.shape[1]
        return (rhs @ w[:n])[:, None, None, None] + 4 * w[None, n : n + 3, None, None] + (VALUE @ w[n + 3 : n + 9])

    wc = logistic(base, y0)
    result = dict(conversion=(expit(prices(wc)) * full).sum((1, 2, 3)))
    truth = known.copy()
    truth[:, :, 0] = person["remain"][tr] - 0.75

    def fit(obs):
        state = (obs * active[:, :, None]).sum(1)
        return logistic(np.c_[base, 3 * state], y0)

    w = fit(truth)
    assignments = players(person, tr, te, outer)
    risk = {}

    def apply(key, assign, damage, w):
        intensity = person["credit"][te] @ (3 * w[-3:]) - hp * damage * 3 * w[-3]
        add = (assign @ intensity[:, None, :, None]).squeeze(-1)
        result[key] = (expit(prices(w) + add[:, None, :, US]) * full).sum((1, 2, 3))
        if outer:
            alive = (assign * pm[:, :, :, None]).sum((1, 2))
            np.testing.assert_allclose(alive.sum(1), pm.sum(1) @ np.arange(6), atol=1e-5)
            risk[key] = (alive, alive * hp * (1 - damage))

    for key, (assign, damage) in assignments.items():
        apply(key, assign, damage, w)
    # Estimate enemy HP under all roster hypotheses using no enemy
    # information except forecast purchase tier and hypothetical counts.
    survivor = THEM[end[tr]]
    eligible = survivor > 0
    target = person["rival"][tr]
    centered = target - 0.75 * survivor

    def enemy(train, test, earlier=None):
        design = np.c_[train, 4 * q, VALUE[end[tr]]]
        w = logistic(design[eligible], (target[eligible] / survivor[eligible]).astype("f"))
        off = 4 * w[None, -9:-6, None, None] + (VALUE @ w[-6:])

        def predict(u):
            return THEM * expit((u @ w[:-9])[:, None, None, None] + off)

        return predict(test), predict(earlier) if earlier is not None else None

    older = np.c_[rhs, extra(old[te])[:, 1:]]
    expected, stale = enemy(a, v, older)
    fit_hp = logistic(np.c_[base, 3 * centered].astype("f"), y0)

    def rival(key, guess):
        result[key] = (expit(prices(fit_hp) + 3 * (guess - 0.75 * THEM) * fit_hp[-1]) * full).sum((1, 2, 3))
        if outer:
            risk[key] = (guess * full).sum((1, 2, 3)) / 5

    rival("rival", expected)
    alive, damage = assignments["vital"]
    carry = (truth * active[:, :, None]).sum(1)
    forecast = person["credit"][te].copy()
    forecast[:, :, 0] -= hp * damage
    value = alive @ forecast[:, None]
    wj = logistic(np.c_[base, 3 * carry, 3 * centered].astype("f"), y0)
    event_hp = expected - 0.75 * THEM
    change = (value @ wj[-4:-1])[:, None, :, US] + wj[-1] * event_hp
    result["joint"] = (expit(prices(wj) + 3 * change) * full).sum((1, 2, 3))
    if outer:
        rival("stale", stale)
        rival("static", enemy(lhs, rhs)[0])
        ws = logistic(np.c_[base, 3 * (carry[:, 0] - centered)].astype("f"), y0)
        result["symmetric"] = (expit(prices(ws) + 3 * ws[-1] * (value[:, None, :, US, 0] - event_hp)) * full).sum(
            (1, 2, 3)
        )
        apply("status", assignments["vital"][0], hp * 0, fit(known))

        def direct(g, h):
            w = logistic(np.c_[g, 4 * q], y0)
            return (b * expit((h @ w[:-3])[:, None] + 4 * w[None, -3:])).sum(1)

        result["direct"] = direct(a, v)
        mask = person["live"][:, :, None]
        pool = np.c_[np.max(np.where(mask, person["now"], -np.inf), 1), np.sum(person["now"] * mask, 1) / mask.sum(1)]
        px = scale(pool, tr)
        result["extended"] = direct(np.c_[a, px(pool[tr])[:, 1:]], np.c_[v, px(pool[te])[:, 1:]])
    return result, risk


def solve(t, z, split):
    series = t["frame"].series.to_numpy()
    y = t["win"].astype(float)
    bank = {}
    actors = {}

    def design(p):
        a = logit(p["vital"].clip(1e-6, 1 - 1e-6))
        b = logit(p["conversion"].clip(1e-6, 1 - 1e-6))
        c = np.full(len(a), 0.12)
        return dict(
            joint_cal=(b, np.c_[c, b * 0.12, (logit(p["joint"]) - b) * 0.6]),
            vital_cal=(a, np.c_[c, a * 0.12]),
            count_cal=(b, np.c_[c, b * 0.12]),
            blend=(b, np.c_[c, b * 0.12, (a - b) * 0.6]),
        )

    for a, b in t["folds"][split]:
        tr, te = a[t["group"]], b[t["group"]]
        assert not np.intersect1d(t["group"][tr], t["group"][te]).size
        if split != "maps":
            assert not np.intersect1d(series[tr], series[te]).size
        p, risk = project(z, tr, te, True)
        groups = np.random.default_rng(16).permutation(np.unique(series[tr]))
        inner = {k: np.full(len(y), np.nan) for k in ("vital", "conversion", "joint")}
        for part in np.array_split(groups, 3):
            check = tr & np.isin(series, part)
            fit = tr & ~check
            assert not np.intersect1d(series[fit], series[check]).size
            pred, _ = project(z, fit, check)
            for k in inner:
                inner[k][check] = pred[k]
        trained = design({k: v[tr] for k, v in inner.items()})
        for k, (base, x) in design(p).items():
            old, val = trained[k]
            p[k] = expit(base + x @ update(val, y[tr], old))
        for k, v in p.items():
            bank.setdefault(k, np.zeros(len(y)))[te] = v
        for k, values in risk.items():
            if isinstance(values, tuple):
                actors.setdefault(k, np.zeros((len(y), 5, 2)))[te] = np.stack(values, axis=-1)
            else:
                actors.setdefault(k, np.zeros(len(y)))[te] = values
    return bank, actors


def calls(t, person, actors, rows, split):
    deaths = 1 - actors["vital"][:, :, 0]
    candidate = person["live"].copy()
    candidate[:, 0] = False
    j = np.where(candidate, deaths, -1).argmax(1)
    a = np.arange(len(j))
    risk = deaths[a, j]
    idx = first(t["r"] * 2 + t["side"], t["tick"], risk, (risk >= 0.2) & (t["size"] >= 2))
    who = j[idx]
    dead = ~person["alive"][idx, who]
    wait = person["death_tick"][idx, who]
    assert np.array_equal(dead, wait <= 128)
    compare = {k: 1 - v[idx, who, 0] for k, v in actors.items() if v.ndim == 3}
    line = len(rows)
    report(
        rows,
        split,
        "death",
        "alert20",
        t["frame"].iloc[idx].reset_index(drop=True),
        dead.astype(float),
        compare,
        [(k, "vital") for k in ("random", "swap", "earlier")],
    )
    for rec in rows[line:]:
        rec.update(hits=dead.sum(), late=((wait >= 64) & dead).sum(), ticks=np.median(wait[dead]))
    print(split, "alerts", len(idx), dead.sum(), risk[idx].mean(), np.median(wait[dead]), flush=True)


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    stock, public, moves, buy = features(t, d)
    fate, _ = events(t, raw)
    code, end = survivors(t, raw, fate)
    y = t["win"].astype("f")
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    person = personal(t, raw, end)
    z = stock, np.c_[stock, public], moves[0], y, buy, fate, initial, code, end, person, moves[1]
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    masks = dict(all=np.arange(len(y)), first=init, later=np.setdiff1d(np.arange(len(y)), init))
    series = t["frame"].series.to_numpy()[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(series, series[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    for split in t["folds"]:
        win, actors = solve(t, z, split)
        scores = {k: round(float(((v - y) ** 2).mean()), 8) for k, v in win.items()}
        print(split, {k: scores[k] for k in ("conversion", "vital", "joint", "rival")}, flush=True)
        calls(t, person, actors, rows, split)
        ref = dict(strict=0.16381523, teams=0.16211470, maps=0.16394228, map_series=0.16483022)
        assert abs(scores["conversion"] - ref[split]) < 1e-6
        for key, ix in masks.items():
            frame = t["frame"].iloc[ix].reset_index(drop=True)
            pairs = [
                (k, "vital")
                for k in (
                    "conversion",
                    "direct",
                    "extended",
                    "earlier",
                    "no_wound",
                    "swap",
                    "random",
                    "anonymous",
                    "status",
                )
            ] + [("count_cal", "vital_cal"), ("conversion", "blend"), ("conversion", "status")]
            pairs.extend(
                [("conversion", k) for k in ["rival", "joint", "symmetric", "joint_cal"]]
                + [(k, "rival") for k in ("static", "stale")]
            )
            report(rows, split, "win", key, frame, y[ix].astype(float), {k: v[ix] for k, v in win.items()}, pairs)
            if key == "all":
                report(
                    rows,
                    split,
                    "hp",
                    "opposition",
                    frame,
                    person["rival"] / 5,
                    {k: v for k, v in actors.items() if v.ndim == 1},
                    [("static", "rival"), ("stale", "rival")],
                )
                for sel in ("mates", "victim"):
                    mask = person["live"] & ((np.arange(5) == 0) == (sel == "victim"))
                    r, j = np.where(mask)
                    meta = t["frame"].iloc[r].reset_index(drop=True)
                    for task, col in (("death", 0), ("hp", 1)):
                        if col:
                            vals = {k: v[r, j, 1] for k, v in actors.items() if v.ndim == 3}
                            actual = person["remain"][r, j]
                        else:
                            vals = {k: 1 - v[r, j, 0] for k, v in actors.items() if v.ndim == 3}
                            actual = 1.0 - person["alive"][r, j]
                        tests = [("anonymous", "vital"), ("earlier", "vital")]
                        if sel == "mates":
                            tests.extend([("random", "vital"), ("swap", "vital")])
                        if col:
                            tests.append(("no_wound", "vital"))
                        report(rows, split, task, sel, meta, actual.astype(float), vals, tests)
    table = pd.DataFrame(rows)
    table.loc[table.task == "hp", ["logloss", "ref_log", "log_gain", "log_low", "log_high"]] = np.nan
    table.to_csv(OUT / "jaspervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

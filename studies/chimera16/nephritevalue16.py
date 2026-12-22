"""Nephrite. Price next survivors by equipment, health and trade order.

Development only. Strict primary is Balance vs Malachite Updated for
friendly round-win Brier on all +32 cases. Keep Malachite's anonymous
screen and report summaries, friendly poses and public observations.
Keep its full two-second casualty model. Refine the mixture into six
pair states per buy tier and remaining roster: wounded victim dead or
alive crossed with shooter alive, dead to helper gunfire, or dead by
other means. Forecast strict trade within the qualifying joint-death
state. A trade requires shooter gun-kills victim, then helper gun-kills
shooter. Estimate it independently of other losses given the state
and inputs. Public and friendly predictors only. Opposing freeze buy,
actual outcomes, anonymous opposing HP and identity of shooter are
for training, scoring and cohort construction only.

Balance projects surviving HP difference and surviving buy quality.
Among alive players, weight average HP by the smaller remaining count
for each side with diminishing returns. Use current gear and armor
on survivors, never any later pickups. Assign unknown opposing gear
according to buy tier using a fixed proxy. Average health and gear
before the win sigmoid for each scenario. Fit to observed training
outcomes. Integrate predicted trade order, pairing, casualty counts
and equipment classes after the sigmoid. Interactions allow late time
and small numbers to change the value of the next casualties.
Use explicit prices of a singleton loss, trading and the remaining
balance. No stacking or calibration on held scores.

Control prices keep counts fixed but ablate health, economy, time or
the trade. Uniform and Rotate change helper-specific allocation only.
Earlier uses earlier friendly poses and activity in personal forecasts.
Current drops additional wounds among survivors, Estimate_static drops
dynamic evidence in the opposing-health forecast. Compare actual and
estimated survivor HP using MSE scaled by 500 in the Brier columns.
The model has no access to opposing health at prediction. Contact
is estimated through proxies. No perception, pickup or causal claims.
First per side-round, overlapping observations. Whole series intervals
condition on estimated scores. Strict excludes clubs, event and map,
Teams omits map exclusion. Maps allows other maps within the series,
Map_series excludes them.

Exploratory equipment controls after the main test. Gear_only adds
one interaction between remaining numbers and survivor equipment
to Updated. Buy_only uses current average friendly gear without
any personal survival weighting. Both multiply by the square root
of the minimum future count. Friendly and Rival split the terms.
Wipe uses only both sides surviving. Present applies the count
scaling at pause. Buy_direct uses Present in direct logistic win
without survival. The opposing purchase proxy is a fixed score of
(-.36, -.10, .20) on Malachite's three hypothetical tiers. Friendly
score is 75% gear / 4000 and 25% armor presence, centered at .75.
Late means >=85 seconds, low_buy current mean total gear below 3000,
thin at least one side at two players or fewer at prediction.
The earlier activity control mixes +16 poses and sensory inputs with
the impact firing history. Further exploratory checks for Present:
Constant adds an equivalent fixed-scale feature. Reverse gives extra
weight to low-count gear. Class scales the entire opposing buy block
in win pricing by sqrt(minimum current count)/2. Coupled_class uses
the same factor for projected counts, saturating with few players.
Time_class instead decreases class weights with elapsed time. The
buy and casualty forecasts remain unchanged. Center subtracts a third
from each purchase indicator before count weighting, removing the
common count term. Min_only keeps the original buy terms and adds
just this common term. Fixed uses a constant matched to the root mean
square of the weight on training rows. Holding the count law
fixed does not remove confounding by the chance of reaching a small
roster or new weapons acquired after freeze.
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
    expand,
    first,
    hazard,
    intervals,
    logistic,
    mixprob,
    report,
    rest,
    scale,
)
from jaspervalue16 import personal, players
from malachitevalue16 import prepare
from scipy.special import expit


def players32(t, end, fate, field):
    # Jasper takes a fixed +16 index. Shift its tick origin only
    # for future event queries; poses already end at +32.
    q = t.copy()
    q["tick"] = t["tick"] + 16
    with np.load(OUT / "popfire-local.npz") as f:
        p = personal(q, f["events"], end)
    np.testing.assert_array_equal(~p["alive"][:, 0], fate[:, 0])
    g = t["g"]
    col = np.arange(len(g)) - t["begin"][g] + 1
    for key, age in (("now", 32), ("old", 16)):
        f = field[age]
        seen = f["strips"].any(3)
        sound = f["notes"].any((3, 4))
        aux = np.concatenate((seen[:, :, -1:], (seen[:, :, -1] & ~seen[:, :, :-1].any(2))[:, :, None], sound), 2)
        dense = np.zeros((*p["live"].shape, aux.shape[-1]), "f")
        dense[:, 0] = aux[np.arange(len(t["r"])), t["v"] % 5]
        dense[g, col] = aux[g, t["person"] % 5]
        p[key] = np.concatenate((p[key], dense), axis=2)
    return p


def project(z, p, tr, te):
    ledger, cases, buy, fate, initial, code, end, y = z
    x, public = ledger[32][:2]
    moves = cases["updated"][1]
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
    mass, base = mixprob(a, v, q, b, fate[tr])
    prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
    law = expand(code[tr])
    score, _ = hazard(a, v, q, branch, initial[tr], code[tr])
    score *= POSSIBLE[initial[te], None, :]
    full = np.zeros((len(v), 3, 6, 36))
    for k in np.unique(initial[te]):
        ids = initial[te] == k
        for j in range(6):
            h = slice(3 * j, 3 * j + 3)
            full[ids, :, j] = prob[ids, :, h] @ SHORT[k, h] + (prob[ids, :, h] * score[ids, :, h]) @ (
                law[k, h] - SHORT[k, h]
            )
    np.testing.assert_allclose(full.sum((1, 2, 3)), 1, atol=1e-5)
    good = states == 5
    ft = logistic(np.c_[a, 4 * q, 3 * np.ones(len(q), "f")][good], fate[tr, 3][good])
    trade = expit((v @ ft[:-4])[:, None] + 4 * ft[-4:-1] + 3 * ft[-1])
    np.testing.assert_allclose((mass[:, :, 5] * trade).sum(1), base[:, 3], atol=1e-5)

    # Reprice trade within state five only. Global and uniform
    # reassign trade probabilities but keep both participants dead.
    def mean(value):
        return (value * full).sum((1, 2, 3))

    counts = end[tr]
    y0 = y[tr]
    roster = np.c_[lhs, 4 * q, VALUE[counts]]

    def price(w):
        n = lhs.shape[1]
        return (rhs @ w[:n])[:, None, None, None] + 4 * w[None, n : n + 3, None, None] + VALUE @ w[n + 3 : n + 9]

    win = {"updated": mean(expit(price(logistic(roster, y0))))}
    # Maintain player-level estimates within count-and-victim states.
    ac = players(p, tr, te, True)
    enemy = THEM[counts]
    active = enemy > 0

    def rival(train, test):
        u = np.c_[train, 4 * q, VALUE[counts]]
        w = logistic(u[active], (p["rival"][tr][active] / enemy[active]).astype("f"))
        eta = (test @ w[:-9])[:, None, None, None] + 4 * w[None, -9:-6, None, None] + VALUE @ w[-6:]
        return expit(eta) * THEM

    estimate = rival(a, v)
    bare = rival(lhs, rhs)
    credit = p["credit"].copy()
    # Average gear and armor deviations on the current roster.
    gear = 0.75 * credit[:, :, 1] + 0.25 * credit[:, :, 2]
    hand = (gear * p["alive"]).sum(1)
    own = p["remain"].sum(1)
    side = x[:, 7]
    late = np.exp(-np.maximum(115 - x[:, 11], 0) / 20) * (1 - x[:, 9])
    quality = np.array([-0.36, -0.1, 0.2])

    def terms(us, them, health, opposing, equipment, opp, elapsed, team):
        weight = np.sqrt(np.minimum(us, them))
        hp = weight * (health / np.maximum(us, 1) - opposing / np.maximum(them, 1))
        buy = weight * (equipment / np.maximum(us, 1) - opp)
        ratio = np.log((us + 0.4) / (them + 0.4))
        return {
            "health": 3 * hp,
            "gear": 2 * buy,
            "late": 2 * elapsed * (2 * team - 1) * abs(ratio),
            "clutch": ratio * (np.minimum(us, them) == 1),
        }

    design = terms(US[counts], enemy, own[tr], p["rival"][tr], hand[tr], q @ quality, late[tr], side[tr])

    def info(name, opposing):
        assign, loss = ac[name]
        ally = p["hp"][te] * (1 - loss)
        hp = (assign @ ally[:, None, :, None]).squeeze(-1)
        eq = (assign @ gear[te, None, :, None]).squeeze(-1)

        def extend(m):
            return np.repeat(m, 3, axis=1)[:, None, :, US]

        return terms(
            US,
            THEM,
            extend(hp),
            opposing,
            extend(eq),
            quality[None, :, None, None],
            late[te, None, None, None],
            side[te, None, None, None],
        ), extend(hp)

    forecast, ally = info("vital", estimate)
    other, unif = info("random", estimate)
    earlier, old = info("earlier", estimate)

    # Same coefficients, separate weighting on the trade branch.
    def fit(names, include):
        table = np.column_stack([roster] + [design[k] for k in names] + [3 * fate[tr, 3] * include])
        return logistic(table.astype("f"), y0)

    def predict(w, names, scenario, chance):
        eta = price(w)
        for j, name in enumerate(names):
            eta = eta + w[len(w) - len(names) - 1 + j] * scenario[name]
        out = mean(expit(eta))
        focus = np.broadcast_to(eta, full.shape)[:, :, 5]
        return out + (full[:, :, 5] * chance[:, :, None] * (expit(focus + 3 * w[-1]) - expit(focus))).sum((1, 2))

    names = list(design)
    pricew = fit(names, True)
    win["balance"] = predict(pricew, names, forecast, trade)
    for k, omit in [
        ("no_hp", ["health"]),
        ("no_gear", ["gear"]),
        ("no_time", ["late", "clutch"]),
        ("tempo", ["health", "gear"]),
    ]:
        take = [j for j in names if j not in omit]
        win[k] = predict(fit(take, True), take, forecast, trade)
    win["no_trade"] = predict(fit(names, False), names, forecast, trade)
    win["flat_trade"] = predict(pricew, names, forecast, np.full_like(trade, fate[tr, 3][good].mean()))
    for k, test in [
        ("uniform", other),
        ("rotate", info("swap", estimate)[0]),
        ("earlier", earlier),
        ("current", info("no_wound", estimate)[0]),
        ("estimate_static", info("vital", bare)[0]),
    ]:
        win[k] = predict(pricew, names, test, trade)
    # Diagnostic pricing with same counts and no trade or health.
    kit = gear.sum(1) / x[:, 0]
    initial_min = np.sqrt(np.minimum(x[:, 0], x[:, 1]))
    final_min = np.sqrt(np.minimum(US, THEM))
    tier = quality[None, :, None, None]
    test = kit[te, None, None, None]
    current = kit[tr]
    level = q @ quality
    eqtest = test - tier
    diff = current - level
    scenarios = [
        ("gear_only", design["gear"], forecast["gear"]),
        ("buy_only", 2 * final_min[counts] * diff, 2 * final_min * eqtest),
        ("friendly", 2 * final_min[counts] * current, 2 * final_min * test),
        ("rival", 2 * final_min[counts] * level, 2 * final_min * tier),
        ("wipe", 2 * (final_min[counts] > 0) * diff, 2 * (final_min > 0) * eqtest),
        ("present", 2 * initial_min[tr] * diff, 2 * initial_min[te, None, None, None] * eqtest),
        ("constant", 4 * diff, 4 * eqtest),
        ("reverse", 2 * (4 - initial_min[tr]) * diff, 2 * (4 - initial_min[te, None, None, None]) * eqtest),
    ]
    for key, train, test0 in scenarios:
        w = logistic(np.c_[roster, train].astype("f"), y0)
        win[key] = mean(expit(price(w) + w[-1] * test0))
    direct = logistic(np.c_[lhs, 4 * q, 2 * initial_min[tr] * diff].astype("f"), y0)
    logits = (
        (rhs @ direct[:-4])[:, None]
        + 4 * direct[None, -4:-1]
        + 2 * initial_min[te, None] * eqtest[:, :, 0, 0] * direct[-1]
    )
    win["buy_direct"] = (expit(logits) * b).sum(1)
    # Does opposing purchase class matter less with depleted numbers?
    # Deal only in hypothetical purchases and counts in test demos.
    for key, train, test0 in [
        ("class", initial_min[tr], initial_min[te, None, None, None]),
        ("coupled_class", final_min[counts], final_min[None, None, None, :]),
        ("time_class", 2 - x[tr, 11].clip(0, 115) / 115, 2 - x[te, None, None, None, 11].clip(0, 115) / 115),
    ]:
        w = logistic(np.c_[lhs, 2 * q * train[:, None], VALUE[counts]].astype("f"), y0)
        eta = (rhs @ w[:-9])[:, None, None, None] + 2 * w[None, -9:-6, None, None] * test0 + VALUE @ w[-6:]
        win[key] = mean(expit(eta))
    trade0 = mass[:, :, 5].sum(1) * fate[tr, 3][good].mean()
    size = 2 * initial_min
    rms = np.sqrt((size[tr] ** 2).mean())
    # A unit of the uncentered component of q has norm 1/sqrt(3).
    for k, train, test0 in [
        ("center", (q - 1 / 3) * size[tr, None], (np.eye(3) - 1 / 3) * size[te, None, None]),
        (
            "min_only",
            np.c_[q * 4, size[tr] / np.sqrt(3)],
            np.concatenate(
                [
                    np.broadcast_to(np.eye(3) * 4, (te.sum(), 3, 3)),
                    np.broadcast_to(size[te, None, None] / np.sqrt(3), (te.sum(), 3, 1)),
                ],
                2,
            ),
        ),
        ("fixed", q * rms, np.broadcast_to(np.eye(3) * rms, (te.sum(), 3, 3))),
    ]:
        w = logistic(np.c_[lhs, train, VALUE[counts]].astype("f"), y0)
        n = lhs.shape[1]
        eta = (rhs @ w[:n])[:, None, None, None] + (test0 @ w[n:-6])[:, :, None, None] + VALUE @ w[-6:]
        win[k] = mean(expit(eta))
    return dict(
        win=win,
        friend_hp=dict(balance=mean(ally) / 5, uniform=mean(unif) / 5, earlier=mean(old) / 5),
        rival_hp=dict(balance=mean(estimate) / 5, estimate_static=mean(bare) / 5),
        trade=dict(balance=base[:, 3], flat=trade0),
    )


def main():
    t, z, field = prepare()
    y = z[-1]
    p = players32(t, z[-2], z[3], field)
    targets = dict(win=y, friend_hp=p["remain"].sum(1) / 5, rival_hp=p["rival"] / 5, trade=z[3][:, 3])
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    h = z[0][32][0]
    masks = dict(
        all=np.arange(len(y)),
        first=init,
        later=np.setdiff1d(np.arange(len(y)), init),
        tied=np.flatnonzero(h[:, 0] == h[:, 1]),
        low_buy=np.flatnonzero(h[:, 22] < 0.75),
        late=np.flatnonzero(h[:, 11] >= 85),
        thin=np.flatnonzero(np.minimum(h[:, 0], h[:, 1]) <= 2),
    )
    series = t["frame"].series.to_numpy()
    ids = series[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    ref = dict(strict=0.16603144, teams=0.16401738, maps=0.16535562, map_series=0.16611925)
    for s, folds in t["folds"].items():
        output = {k: {} for k in targets}
        for train, test in folds:
            tr, te = train[t["group"]], test[t["group"]]
            assert not np.any(tr & te)
            if s != "maps":
                assert not np.intersect1d(series[tr], series[te]).size
            bank = project(z, p, tr, te)
            for task, scores in bank.items():
                for key, value in scores.items():
                    output[task].setdefault(key, np.zeros(len(y)))[te] = value
        for task, label in targets.items():
            scores = {k: round(float(((v - label) ** 2).mean()), 8) for k, v in output[task].items()}
            print(s, task, scores, flush=True)
            if task == "win":
                assert abs(scores["updated"] - ref[s]) < 1e-6
            pairs = [(k, "balance") for k in scores if k != "balance"]
            if task == "win":
                pairs.extend(
                    [
                        ("updated", "gear_only"),
                        ("updated", "buy_only"),
                        ("updated", "present"),
                        ("updated", "wipe"),
                        ("buy_only", "gear_only"),
                        ("updated", "rival"),
                        ("updated", "friendly"),
                        ("updated", "class"),
                        ("updated", "coupled_class"),
                        ("updated", "time_class"),
                        ("constant", "present"),
                        ("reverse", "present"),
                        ("present", "class"),
                        ("updated", "center"),
                        ("updated", "min_only"),
                        ("updated", "fixed"),
                        ("min_only", "class"),
                        ("fixed", "class"),
                    ]
                )
            for key, ix in masks.items():
                if (s != "strict" or task != "win") and key not in ("all", "first", "thin"):
                    continue
                frame = t["frame"].iloc[ix].reset_index(drop=True)
                bank = {k: v[ix] for k, v in output[task].items()}
                if task.endswith("hp"):
                    for a, b in pairs:
                        loss = (label[ix] - bank[a]) ** 2
                        new = (label[ix] - bank[b]) ** 2
                        ci = intervals(frame, np.ones(len(ix)) / len(ix), (loss - new)[:, None])
                        rows.append(
                            dict(
                                split=s,
                                task=task,
                                scope=key,
                                ref=a,
                                model=b,
                                n=len(ix),
                                series=frame.series.nunique(),
                                base=loss.mean(),
                                brier=new.mean(),
                                gain=(loss - new).mean(),
                                low=ci["series_low"][0],
                                high=ci["series_high"][0],
                                rate=label[ix].mean(),
                                mean=bank[b].mean(),
                            )
                        )
                else:
                    report(rows, s, task, key, frame, label[ix].astype(float), bank, pairs)
    pd.DataFrame(rows).to_csv(OUT / "nephritevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

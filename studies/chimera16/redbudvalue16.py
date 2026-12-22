"""Redbud. Which part of a 15-second plant forecast changes round value?

Primary fixed before scoring: strict all-clock T-win Brier, Inventory vs
Sumac Average. Restore Yarn's six outcomes at each Sumac probability,
holding its 15-second resolution masses and the plant vs continuing
winner odds ratio fixed. Inventory changes the log odds of planting
within 15s by Quince Context minus Spatial. Preserve each conditional
winner and the relative frequencies of continuing, T end and CT end
without planting. This is a forecast of round outcomes, not an effect
of changing utility. No observed future event determines an update.
Strict excludes event, teams and map. No held result or prediction
enters fitting. The development series overlap substantial past search.

Secondary diagnostics use the same calculation with teams' aggregate
inventory, rotated individual assignment, stale local inventory and
without recent fire fields. Replace uses Quince Transfer for the whole
plant probability (including temporal and mortality changes). Compare
the same odds shift on the earlier Rowan Credit anchor. Direct uses
the difference of refitted Context and Spatial win logits directly at
Sumac. Conditional instead changes winner odds only inside the ongoing
and planted branches, using separate logistic regressions trained on
the corresponding realized branch within each outer training sample.
Combined changes both conditional values and plant chance. Price odds
shifts are limited to +/-0.10, resolution odds shifts are unscaled.
The conditional changes preserve certain wins and losses. Hindsight
is a retrospective price sensitivity audit using observed plant or
no plant, not a forecast and not an optimal score bound.

Spatial = Iroko roster, Meranti arrival and route features plus local
mass and urgency gate. Context also includes team and proximity-weighted
weapons, utility, CT kit indicators and recent fire-grenade events.
Proximity is measured to a site selected using current carrier location
or team formation. See quincevalue16 for exact controls. Late is at most
25 seconds left before the nominal deadline. Active is at least .25
Yarn plant chance. Review balances series, round, pause. Series intervals
hold estimates fixed and omit selection and training uncertainty.
Secondary after primary scoring: Regress separately for plant and win
on Spatial plus current carrier Quay inputs (including earlier buttons)
and the Passage end design with projected enemy pressure. This is the
Nuisance benchmark. Compute a single Newton step to add Context inventory
terms with penalty 625, using the training-only Fisher matrix to remove
the induced change in nuisance terms (ridge 100, intercept free). Transfer
the resulting held logit change limited to +/-0.10 to Yarn plants and
Sumac wins (Residual). Stock uses team totals alone. Rotated moves local
equipment between living teammates. Nuisance_plus scores this update
on the nuisance benchmark itself. Residual_price changes win only through
Yarn plant mass. No joint recalibration on held forecasts.
Positive gains reduce Brier. No independent confirmation or reserve use.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from jarrahvalue16 import logistic
from larchearly16 import LINK, WIN, joint
from merantivalue16 import prepare
from order16 import weights
from quincevalue16 import feature
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def data(d):
    z = prepare(d)
    feature(z)
    r = z["r"]
    y15 = load("passagegrid", r, "y15")[0]
    plant = np.isin(y15, [1, 2])
    np.testing.assert_array_equal(plant, z["targets"]["plant15"])
    z["branch"] = {"direct": np.ones(len(r), bool), "planted": plant, "ongoing": y15 == 0}
    np.testing.assert_array_equal(y15[y15 >= 3] - 3, z["targets"]["win"][y15 >= 3])
    z["folds"] = folds(d, r, "strict")
    with np.load(OUT / "oakgrid-local.npz") as t:
        np.testing.assert_array_equal(t["r"], r)
        np.testing.assert_array_equal(t["strict_train"], z["folds"][0])
        np.testing.assert_array_equal(t["strict_test"], z["folds"][1])
        z["core"] = t["teams_test"].any(0)
    return z


def fits(z):
    r = z["r"]
    chance = dict(
        zip(
            ("context", "team", "spatial", "replacement"),
            load("quincevalue-strict", r, "plant15", "team", "spatial", "transfer"),
            strict=True,
        )
    )
    win = z["targets"]["win"]
    out = {}
    n = len(r)
    for design_name in ("context", "spatial", "shuffled", "stale", "no_heat"):
        x = z["context"] if design_name == "context" else z["diagnostic"][design_name]
        if design_name in ("context", "spatial"):
            tasks = z["branch"]
            y = win
        else:
            tasks = {"plant": np.ones(n, bool)}
            y = z["targets"]["plant15"]
        pred = {key: np.full(n, np.nan) for key in tasks}
        for tr, te in zip(*z["folds"], strict=True):
            for key, scope in tasks.items():
                use = tr & scope
                u = design(x, use)
                a = u[use]
                b = logistic(a, a[:, :0], y[use])
                pred[key][te] = b[0] + u[te] @ b[1:]
        assert all(np.isfinite(v).all() for v in pred.values())
        if "plant" in pred:
            chance[design_name] = expit(pred["plant"])
        else:
            out[design_name] = pred
    deltas = {key: (out["context"][key] - out["spatial"][key]).clip(-0.1, 0.1) for key in z["branch"]}
    return chance, deltas


def shift(p, delta):
    return p * np.exp(delta) / (1.0 + p * np.expm1(delta))


def update(z, policy, chance, deltas, residual):
    r = z["r"]

    def get(name, key):
        return load(f"{name}-strict-{policy}", r, key)[0]

    anchor = get("sumacblend", "average")
    credit = get("rowanblend", "credit")
    law = get("yarnflow", "relay_none")
    q = law @ LINK
    past = q[:, 1]
    assert (past > 0).all() and (past < 1).all()
    cond = law[:, [1, 3]] / q[:, :2].clip(min=1e-12)
    target = {"base": past}
    for name in ("context", "team", "shuffled", "stale", "no_heat"):
        effect = logit(chance[name].clip(1e-8, 1 - 1e-8)) - logit(chance["spatial"].clip(1e-8, 1 - 1e-8))
        target["inventory" if name == "context" else name] = shift(past, effect)
    target["replace"] = chance["replacement"]

    def reconcile(p):
        old = joint(q, cond, p)
        np.testing.assert_allclose(old @ WIN, p, atol=1e-7)
        plant = old[:, 3] / past
        rest = (old[:, 1] + old[:, 5]) / (1 - past)
        return old, plant, rest

    old, plant, rest = reconcile(anchor)

    def price(v):
        return rest * (1 - v) + plant * v

    bank = {k: price(v) for k, v in target.items()}
    np.testing.assert_allclose(bank["base"], anchor, atol=1e-7)
    bank["base"] = anchor
    v = target["inventory"]
    revised = old.copy()
    revised[:, 2:4] *= (v / past)[:, None]
    revised[:, [0, 1, 4, 5]] *= ((1.0 - v) / (1.0 - past))[:, None]
    np.testing.assert_allclose(revised.sum(1), 1.0, atol=1e-8)
    np.testing.assert_allclose(revised @ WIN, bank["inventory"])
    bank["direct"] = shift(anchor, deltas["direct"]).clip(q[:, 3], 1 - q[:, 2])
    changed_plant = shift(plant, deltas["planted"])
    ongoing = old[:, 1] / q[:, 0].clip(min=1e-12)
    changed_rest = (old[:, 5] + q[:, 0] * shift(ongoing, deltas["ongoing"])) / (1 - past)
    bank["conditional"] = changed_plant * past + changed_rest * (1 - past)
    bank["combined"] = changed_plant * v + changed_rest * (1 - v)
    _, plant_credit, rest_credit = reconcile(credit)
    bank["credit"] = credit
    bank["credit_update"] = plant_credit * v + rest_credit * (1 - v)

    for task, book in (("win", bank), ("plant15", target)):
        ctl = residual[task]
        for name in ("residual", "rotated", "stock"):
            change = shift(book["base"], ctl[name])
            book[name] = change if task == "plant15" else change.clip(q[:, 3], 1 - q[:, 2])
        book["nuisance"] = expit(ctl["nuisance"])
        book["nuisance_plus"] = expit(ctl["nuisance"] + ctl["residual"])
    bank["residual_price"] = price(target["residual"])
    assert all(np.isfinite(u).all() and u.min() >= -1e-8 and u.max() <= 1 + 1e-8 for u in bank.values())
    # This retrospective diagnostic is never mixed into a legal forecast.
    witness = dict(base=anchor, hindsight=price(z["targets"]["plant15"]))
    return bank, target, witness, plant - rest


def innovation(z):
    r = z["r"]
    (buttons,) = load("quaygrid", r, "x")
    (end,) = load("passagegrid", r, "end")
    holder = (buttons * z["c"][:, :, None]).sum(1)
    spatial = z["diagnostic"]["spatial"]
    controls = np.c_[spatial, holder, end]
    # Use actions of the C4 holder and projected angles as nuisance.
    team = z["diagnostic"]["team"]
    inventories = {}
    raw = z["context"]
    # Current inventory fields only. Skip proximity sums and gate in
    # Context because Spatial already includes those.
    inventories["residual"] = np.c_[
        team[:, spatial.shape[1] :],
        raw[:, spatial.shape[1] - 3 + 10 : spatial.shape[1] - 3 + 20],
        raw[:, -10:-9],
        raw[:, -4:],
    ]
    # Same columns in Quince order used for the reassignment control.
    inventories["rotated"] = z["diagnostic"]["shuffled"][:, spatial.shape[1] :]
    inventories["stock"] = team[:, spatial.shape[1] :]
    np.testing.assert_array_equal(inventories["residual"][:, :15], inventories["rotated"][:, :15])
    np.testing.assert_allclose(inventories["residual"][:, -5], inventories["rotated"][:, -5])
    keys = ["nuisance", *inventories]
    record = {task: {k: np.full(len(r), np.nan) for k in keys} for task in z["targets"]}
    for tr, te in zip(*z["folds"], strict=True):
        x = design(controls, tr)
        x = np.c_[np.ones(len(x)), x]
        u = x[tr]
        v = x[te]
        a = {k: design(fields, tr) for k, fields in inventories.items()}
        for task, labels in z["targets"].items():
            y = labels[tr]
            b = logistic(u[:, 1:], u[:, :0], y)
            p = expit(u @ b)
            record[task]["nuisance"][te] = v @ b
            fisher = p * (1 - p)
            g = u.T * fisher
            h = g @ u + np.diag(np.r_[0.0, np.full(u.shape[1] - 1, 100.0)])
            for k, stock in a.items():
                train = stock[tr]
                cross = g @ train
                projection = np.linalg.solve(h, cross)
                # Profiled gradient: at a ridge optimum the score of
                # nuisance variables net of penalty vanishes.
                cov = (train.T * fisher) @ train - cross.T @ projection
                step = np.linalg.solve(cov + 625 * np.eye(train.shape[1]), train.T @ (y - p))
                record[task][k][te] = ((stock[te] - v @ projection) @ step).clip(-0.1, 0.1)
    for fields in record.values():
        assert all(np.isfinite(y).all() for y in fields.values())
    return record


def score(rows, z, policy, law):
    bank, plant, witness, spread = law
    y = z["targets"]["win"]
    hit = z["targets"]["plant15"]
    ix = np.arange(len(y))
    scopes = dict(all=ix)
    if policy == "clock":
        scopes.update(
            core=ix[z["core"]],
            extra=ix[~z["core"]],
            first=z["g"]["first"],
            active=ix[plant["base"] >= 0.25],
            late=ix[z["left"] <= 25],
        )
    for scope, idx in scopes.items():
        f = z["frame"].iloc[idx].reset_index(drop=True)
        w = weights(f) if policy == "review" else np.ones(len(f))
        for task, truth, pred in (("win", y, bank), ("plant15", hit, plant), ("privileged", y, witness)):
            if task == "privileged":
                tests = [("base", "hindsight")]
            else:
                tests = [("base", "inventory"), ("base", "replace")]
                if scope == "all":
                    tests += [(k, "residual") for k in ("base", "rotated", "stock")] + [
                        ("nuisance", "nuisance_plus"),
                        ("base", "stock"),
                        ("base", "rotated"),
                    ]
                    if task == "win":
                        tests += [("base", "residual_price")]
                    tests += [(k, "inventory") for k in ("team", "shuffled", "stale", "no_heat")]
                if task == "win":
                    tests += [("base", k) for k in ("direct", "conditional", "combined")]
                    if scope == "all":
                        tests += [("credit", "credit_update"), ("conditional", "combined")]
            evaluate(
                rows, "strict", policy, scope, f, truth[idx], {k: u[idx] for k, u in pred.items()}, tests, w, task=task
            )
            for a in rows[-len(tests) :]:
                delta = pred[a["model"]][idx] - pred[a["ref"]][idx]
                a["rms"] = np.sqrt(np.average(delta**2, weights=w))
                a["price"] = np.average(spread[idx], weights=w)
                a["negative"] = np.average(spread[idx] < 0, weights=w)
                if (scope == "all" and policy == "clock") or (a["model"] == "inventory" and a["ref"] == "base"):
                    print(
                        policy,
                        task,
                        scope,
                        a["ref"],
                        a["model"],
                        *(round(a[k], 8) for k in ("base", "score", "gain", "low", "high", "rms")),
                        flush=True,
                    )


def main():
    d = development()[0]
    z = data(d)
    chance, deltas = fits(z)
    residual = innovation(z)
    rows = []
    for policy in ("clock", "review"):
        law = update(z, policy, chance, deltas, residual)
        score(rows, z, policy, law)
    pd.DataFrame(rows).to_csv(OUT / "redbudvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

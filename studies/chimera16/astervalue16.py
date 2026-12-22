"""Aster. Competing objective progress, wipes and timeout after an injury.

Primary fixed before scoring. Strict development injured-side Brier of
Aster vs Matched. Matched takes Zinnia Transit at its original 50% mixing
weight on the first eligible injury and its unblended conditional forecast
after a strictly earlier eligible impact. Aster uses the identical gate
on the equal average of forecasts at two horizons, 8 s and 24 s. The gate
is exploratory, motivated by Zinnia, not learned on these held forecasts.
Tied initial impacts share the gate. First for reporting uses row order.

At each horizon predict plant first (even if the round later ends), then
a team wipe for paths without a plant. Learn which side is wiped given
a wipe. With neither event, reaching the 115-second deadline is a CT win.
Earlier unresolved and planted states use separate win fits. Price these
states under 1,024 hypothetical loss sets by tick +128, integrating with
the fixed held Joint forecast. Slot-specific losses enter plant and wipe
risks. Remaining rosters, gear and objective pressure condition state
values. As in Transit, centered personal contrasts in the fitted win
heads are set to zero when pricing scenarios. Wipes implied by a depleted
team are enforced on nonplant paths. This decomposition uses overlapping
horizons, not a claim about action order, perceived cues or causality.

Smooth omits that depletion rule. Blind ignores the timeout rule and
uses the unresolved price when the deadline binds. Wrong reassigns role
effects to another living teammate. Equal is always half Objective. Short
and Long use one horizon. All controls except Equal keep the same gate.

Terminal and Certain are exploratory controls added after scoring Aster.
They keep the matched 15 s model and prior. Terminal imposes final
outcomes for 2 s scenarios depleting exactly one team on no-plant paths.
Certain also suppresses plant prediction on these paths unless the C4
was already drawn at impact. Activation is an imperfect proxy for planting.
Neither uses actual future casualties or plant actions at prediction.

Training uses actual injury outcomes and regular-clock priors from the
outer training fold only. All injury-time inputs stop at the hit. Future
labels and survival are never used to filter test episodes. Overlapping
development splits, equal-event Brier and paired series intervals without
retraining or model-selection uncertainty. Clean excludes shared players.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from zinniaground16 import features
from zinniavalue16 import (
    BITS,
    INDEX,
    OUT,
    count_grid,
    counts,
    depletion,
    design,
    evaluate,
    first,
    fit,
    folds,
    inputs,
    intercept,
    load,
    offset,
    roles,
    setup,
    splits,
)

HORIZONS = (8, 24)


def paths(z, h):
    t = z["t"]
    e = t["e"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        remaining = f["remaining"][e]
        lag = f["plant"][e] - t["clock"]
        age = t["clock"] - f["start"][e]
    np.testing.assert_allclose(z["clock"], age / 64)
    plant = lag <= h * 64
    end = (remaining <= h * 64) & ~plant
    gone = (t["dt"].reshape(len(e), 2, 5).max(2) <= remaining[:, None]) & end[:, None]
    assert not gone.all(1).any()
    wipe = gone.any(1)
    timeout = end & ~wipe
    limit = age >= (115 - h) * 64
    unresolved = ~(plant | end)
    np.testing.assert_array_equal(timeout, limit & ~plant & ~wipe)
    np.testing.assert_array_equal(z["y"][timeout], z["side"][timeout] < 0)
    np.testing.assert_array_equal(z["y"][wipe], gone[wipe, 1])
    print(h, "plant, wiped, timeout, live", plant.sum(), gone.sum(0), timeout.sum(), unresolved.sum(), flush=True)
    return plant, wipe, limit, unresolved


def state_head(mask, label, v, x, terms, grid, role, personal, peer):
    beta = fit(np.c_[x[mask], terms[mask], personal[mask]], label[mask].astype(float), 300)
    m = x.shape[1]
    k = m + terms.shape[1]
    base = ((x[v] @ beta[:m])[:, None] + grid @ beta[m:k])[:, INDEX]
    weights = role[v] @ beta[k:]
    wrong = weights[np.arange(len(weights))[:, None], peer[v]]
    return [expit(base + unit @ BITS.T) for unit in (weights, wrong)]


def value_head(mask, y, v, x, prior, terms, grid, personal):
    beta = fit(np.c_[x[mask], terms[mask], personal[mask]], y[mask], 300, prior[mask])
    m = x.shape[1]
    return expit((prior[v] + x[v] @ beta[:m])[:, None] + grid @ beta[m : m + terms.shape[1]])


def panel(z, s, raw, state, role, transition, paths_by_h, weight, data):
    t, d, r, y = z["t"], z["d"], z["r"], z["y"]
    n = len(r)
    with np.load(OUT / f"zinniavalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        bank = {k: f[k] for k in ("objective", "transit", "named", "named75", "named100", "branch")}
    objective = bank["objective"]
    bank["matched"] = objective + 2 * weight * (bank["transit"] - objective)
    bank["terminal"] = np.full(n, np.nan)
    bank["certain"] = np.full(n, np.nan)
    _, original, plant15, end15 = data
    law = load(t, s, "joint")[0]
    loss = z["loss"]
    obs = loss.reshape(n, 2, 5).sum(2)[:, None]
    terms = counts(z["count"], obs[:, 0, 0], obs[:, 0, 1])
    orient = np.c_[terms[:, :6] * z["side"][:, None], terms[:, 6:], depletion(z["count"], obs, z["side"])[:, 0]]
    named = (loss[:, :, None] * role).sum(1)
    tnamed = (loss[:, :, None] * transition).sum(1)
    k = np.arange(36)
    candidate = np.stack([k % 6, k // 6], axis=1)[None]
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    hits = np.zeros(n)
    curves = {
        k: np.full((2, n), np.nan)
        for k in ("aster", "smooth", "blind", "wrong", "plant", "wipe", "timeout", "pswap", "wswap")
    }
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r], te[r]
        np.testing.assert_array_equal(u, a[j])
        np.testing.assert_array_equal(v, b[j])
        hits[v] += 1
        prior = offset(z, tr, False)
        grid = count_grid(z["count"][v])
        tgrid = grid.copy()
        tgrid[:, :, :6] *= z["side"][v, None, None]
        tgrid = np.concatenate([tgrid, depletion(z["count"][v], candidate, z["side"][v])], axis=2)
        x = intercept(design(raw, u))
        value = (y, v, x, prior, terms, grid, named)
        depleted = z["count"][v, None, :] == candidate
        forced = depleted.any(2)[:, INDEX]
        took = depleted[:, :, 1][:, INDEX]
        w = law[v]
        baseargs = (v, intercept(design(original, u)), orient[:, :8], tgrid[:, :, :8], transition, tnamed, z["peer"])
        p15 = state_head(u, plant15, *baseargs)[0]
        q15 = state_head(u & ~plant15, end15, *baseargs)[0]
        pa, pb, pc = [value_head(u & mask, *value)[:, INDEX] for mask in (plant15, end15, ~(plant15 | end15))]
        no_plant = q15 * pb + (1 - q15) * pc
        original15 = (w * (p15 * pa + (1 - p15) * no_plant)).sum(1)
        np.testing.assert_allclose(original15, 2 * bank["transit"][v] - objective[v], atol=1e-7)
        depleted_one = depleted.sum(2)[:, INDEX] == 1
        no_plant = np.where(depleted_one, took, no_plant)
        for key, gate in [
            ("terminal", p15),
            ("certain", np.where(depleted_one & (original[v, None, 1] == 0), 0.0, p15)),
        ]:
            path = (w * (gate * pa + (1 - gate) * no_plant)).sum(1)
            bank[key][v] = objective[v] + weight[v] * (path - objective[v])
        for idx, (plant, wipe, limit, unresolved) in enumerate(paths_by_h):
            g = intercept(design(state[idx], u))
            stateargs = (v, g, orient, tgrid, transition, tnamed, z["peer"])
            plantp = state_head(u, plant, *stateargs)
            wipep = state_head(u & ~plant, wipe, *stateargs)
            planted = value_head(u & plant, *value)[:, INDEX]
            won = value_head(u & wipe, *value)[:, INDEX]
            ongoing = value_head(u & unresolved, *value)[:, INDEX]
            after = np.where(limit[v, None], (z["side"][v, None] < 0).astype(float), ongoing)
            for i, (p, q) in enumerate(zip(plantp, wipep, strict=True)):
                finish = (1 - p) * np.where(forced, 1.0, q)
                alive = (1 - p) - finish
                score = p * planted + finish * np.where(forced, took, won) + alive * after
                curves["wrong" if i else "aster"][idx, v] = (score * w).sum(1)
                curves["pswap" if i else "plant"][idx, v] = (p * w).sum(1)
                curves["wswap" if i else "wipe"][idx, v] = (finish * w).sum(1)
                if i == 0:
                    curves["timeout"][idx, v] = (alive * w).sum(1) * limit[v]
                    curves["blind"][idx, v] = ((score + alive * (ongoing - after)) * w).sum(1)
                    curves["smooth"][idx, v] = ((p * planted + (1 - p) * (q * won + (1 - q) * after)) * w).sum(1)
    np.testing.assert_array_equal(hits, 1)
    for name in ("aster", "wrong", "blind", "smooth"):
        bank[name] = objective + weight * (curves[name].mean(0) - objective)
    bank["equal"] = 0.5 * (objective + curves["aster"].mean(0))
    for idx, name in enumerate(("short", "long")):
        bank[name] = objective + weight * (curves["aster"][idx] - objective)
    assert all(np.isfinite(p).all() and p.min() > -1e-8 and p.max() < 1 + 1e-8 for p in bank.values())
    return bank, curves


def main():
    z = setup()
    data = inputs(z)
    raw, base, _, _ = data
    role, transition = roles(z)
    age, loc, _, _ = features(z)
    paths_by_h = [paths(z, h) for h in HORIZONS]
    state = []
    left = 115 - z["clock"]
    for h in HORIZONS:
        soon = expit(h - left)
        state.append(
            np.c_[
                base,
                soon,
                left <= h,
                soon[:, None] * base[:, :4],
                base[:, 0, None] * base[:, 8:12],
                left <= 4,
                age,
                loc,
            ]
        )
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    k = np.arange(len(frame))
    firstidx = first(z["r"], z["t"]["clock"], -k)
    earliest = np.full(len(z["d"]), np.inf)
    np.minimum.at(earliest, z["r"], z["t"]["clock"])
    later = z["t"]["clock"] > earliest[z["r"]]
    weight = np.where(later, 1.0, 0.5)
    scopes = dict(all=k, first=firstidx, later=k[later], late=k[left <= 25])
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        bank, curves = panel(z, s, raw, state, role, transition, paths_by_h, weight, data)
        for scope, ix in scopes.items():
            tests = [
                ("matched", "aster"),
                ("matched", "terminal"),
                ("matched", "certain"),
                ("transit", "equal"),
                ("named", "aster"),
                ("named75", "aster"),
                ("wrong", "aster"),
                ("blind", "aster"),
            ]
            if scope in ("all", "first"):
                tests.extend(
                    [
                        ("smooth", "aster"),
                        ("short", "aster"),
                        ("long", "aster"),
                        ("branch", "aster"),
                        ("named100", "aster"),
                    ]
                )
            evaluate(
                rows,
                s,
                "impact",
                scope,
                frame.iloc[ix].reset_index(drop=True),
                z["y"][ix],
                {k: p[ix] for k, p in bank.items()},
                tests,
                np.ones(len(ix)),
            )
            for row in rows[-len(tests) :]:
                if scope == "all" or row["ref"] == "matched":
                    print(
                        s,
                        scope,
                        row["ref"],
                        row["model"],
                        *(round(row[k], 7) for k in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
        for idx, h in enumerate(HORIZONS):
            plant, wipe, limit, unresolved = paths_by_h[idx]
            target = limit & ~(plant | wipe)
            for name, other, outcome in [
                ("plant", "pswap", plant),
                ("wipe", "wswap", wipe),
                ("timeout", "zero", target),
            ]:
                pred = {name: curves[name][idx], other: np.zeros(len(k)) if other == "zero" else curves[other][idx]}
                evaluate(
                    rows,
                    s,
                    "impact",
                    "all",
                    frame,
                    outcome.astype(float),
                    pred,
                    [(other, name)],
                    np.ones(len(k)),
                    task=f"{name}{h}",
                )
    pd.DataFrame(rows).to_csv(OUT / "astervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

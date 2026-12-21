"""Separate information in a casualty forecaster from marginalization.

All development preplant anchors. Fit direct and hypothetical-roster
models using the same snapshot movement covariates as radarwin16. Hold
current fight summaries fixed for every branch. Include gapopener's
symmetric peaks and totals plus directed pair summaries for the carrier,
the closest other T, and the closest CT to the carrier's nearer site.
If no carrier is recorded, use the site with highest T proximity.

The supervised control gives both fits the entire expected change to the
roster and route design under predicted casualty probabilities. Train
these probabilities in inner folds excluding each series and the entire
outer test fold. At test use the same original gapopener probability
vector as in radarwin16. Compare taking the expected roster first,
appending expected changes alone (innovation), or also including raw
fight summaries (score). No held labels select a branch. The 20-second
plant and 3-second casualty intervals can overlap in either event order.
"""

import numpy as np
import pandas as pd
from gapcascade16 import opening
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapopener16 import build, conditional, logistic
from history16 import OUT, development, folds, load_forecasts
from radarwin16 import grid, mass
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def summaries(r, live, pairs):
    rr, i, j, z, agg, sides = pairs
    used = np.isin(rr, r)
    row = np.searchsorted(r, rr[used])
    i, j, z, sides = i[used], j[used], z[used], sides[used]
    start = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    np.testing.assert_array_equal(row[start], np.arange(len(r)))
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :, 0].astype(bool)
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][r, :, -1, :, 0]
    ts = live & (np.arange(10)[None, :] < 5)
    ct = live & ~ts
    site = (np.exp(-dist / 850) * np.where(inv.any(1, keepdims=True), inv, ts)[:, None]).sum(2).argmax(1)
    near = dist[np.arange(len(r)), site]
    front = np.where(ts & ~inv, near, np.inf).argmin(1)
    guard = np.where(ct, near, np.inf).argmin(1)
    # z begins with distance, proximity, height, aim. Columns 10/11
    # are clear and possible, 17 projected opening, 24 opening x aim.
    peak = z[:, [1, 3, 10, 11, 17, 24]]
    # T minus CT aim, current possible sight, recent fire, recent steps
    # and available rounds. Use signed summaries with no future pair labels.
    signed = sides[:, [8, 14, 19, 23, 43]]
    pressure = np.maximum.reduce([z[:, 1], z[:, 11], z[:, 24]])

    def group(mask):
        high = np.maximum.reduceat(peak * mask[:, None], start, axis=0)
        w = pressure * mask
        weighted = np.add.reduceat(signed * w[:, None], start, axis=0)
        return np.c_[high, weighted]

    focus = group(inv[row, i])
    attack = group((i == front[row]) & ~inv[row, i])
    defence = group(j == guard[row])
    return np.c_[agg[r], focus, attack, defence]


def nested_mass(d, tr, r, pairs, killer, victim):
    """OOF projected casualties for training snapshots, never for held evaluation."""
    rr, i, j, z, agg, sides = pairs
    event = killer >= 0
    outcome = (np.minimum(killer, victim)[rr] == i) & (np.maximum(killer, victim)[rr] == j)
    tkill = killer[rr] == i
    p = np.zeros((len(r), 11))
    assigned = np.zeros(len(r), bool)
    groups = pd.factorize(d.series.iloc[tr], sort=True)[0] % 3
    for f in range(3):
        fit = tr[groups != f]
        predict = tr[groups == f]
        active = np.isin(r, predict)
        if not active.any():
            continue
        assert not set(d.series.iloc[fit]) & set(d.series.iloc[predict])
        assert not assigned[active].any()
        assigned[active] = True
        a = np.isin(rr, fit)
        b = np.isin(rr, r[active])
        row = np.searchsorted(r, rr[b])
        overall = logistic(agg, event, fit, r[active])
        matchup = conditional(z, outcome, rr, a & event[rr], b)
        first = logistic(sides, tkill, a & outcome, b)
        p[active, 0] = 1 - overall
        pair_mass = matchup * (1 - p[row, 0])
        np.add.at(p, (row, j[b] + 1), pair_mass * first)
        np.add.at(p, (row, i[b] + 1), pair_mass * (1 - first))
    np.testing.assert_array_equal(assigned, np.isin(r, tr))
    np.testing.assert_allclose(p[assigned].sum(1), 1)
    return p


def estimate(x, extra, q, targets, train, test):
    """Fit on the selected training roster, score each held scenario."""
    xt = np.c_[x[train, q[train]], extra[train]]
    keep = np.ptp(xt, axis=0) > 0
    scale = StandardScaler().fit(xt[:, keep])
    tx = scale.transform(xt[:, keep])
    result = []
    for y in targets:
        model = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100)
        model.fit(tx, y[train])
        assert model.n_iter_.max() < 100
        beta = np.zeros(len(keep))
        beta[keep] = model.coef_[0] / scale.scale_
        bias = model.intercept_[0] - scale.mean_ @ beta[keep]
        width = x.shape[-1]
        shift = extra[test] @ beta[width:] + bias
        result.append(expit(x[test] @ beta[:width] + shift[:, None]))
    return np.stack(result, axis=2)


def run(d, n, r, live, x, pairs, fight, killer, victim, targets, split):
    use = (r >= n) == (split == "extra")
    idx = r[use]
    cases = mass(split, idx, live[use])
    p = cases["actual"]
    q = victim[r] + 1
    assert np.c_[np.ones(len(r), bool), live][np.arange(len(q)), q].all()
    estimators = {}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train, test = np.flatnonzero(np.isin(r, tr)), np.flatnonzero(np.isin(r, te))
        if not len(test):
            continue
        prior = nested_mass(d, tr, r, pairs, killer, victim)
        prior[test] = p[np.searchsorted(idx, r[test])]
        assert not prior[:, 1:][~live].any()
        delta = (prior[:, :, None] * (x - x[:, :1])).sum(1)
        # A same-width direct predictor on the expected roster. Train on
        # projected states, with no realized casualty used here.
        if "expected" not in estimators:
            estimators["expected"] = np.full((len(r), 1, 2), np.nan)
        assert np.isnan(estimators["expected"][test]).all()
        estimators["expected"][test] = estimate(
            x[:, :1] + delta[:, None], np.empty((len(r), 0)), np.zeros_like(q), targets, train, test
        )
        for key, extra in dict(fight=fight, score=np.c_[fight, delta], innovation=delta).items():
            for tag, features, branch in [("", x[:, :1], np.zeros_like(q)), ("_next", x, q)]:
                bank = estimators.setdefault(key + tag, np.full((len(r), features.shape[1], 2), np.nan))
                assert np.isnan(bank[test]).all()
                bank[test] = estimate(features, extra, branch, targets, train, test)
    assert all(np.array_equal(np.isfinite(v).all((1, 2)), use) for v in estimators.values())
    pred = {}
    with np.load(OUT / f"radarwin-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        for key in ["move", "move_next"]:
            pred[key] = np.c_[z["plant_" + key], z["win_" + key]]
    for key, v in estimators.items():
        if v.shape[1] == 1:
            pred[key] = v[use, 0]
        else:
            pred[key] = (v[use] * p[:, :, None]).sum(1)
            for control in ["neutral", "same_side"]:
                pred[key + "_" + control] = (v[use] * cases[control][:, :, None]).sum(1)
    return use, pred


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, live, forms = grid(d, h)
    killer, victim, _ = opening(h)
    targets = [np.load(OUT / "plantregion-local.npz")["delay"][r] <= 20, d.win.to_numpy()[r]]
    pairs = build(d, h)
    fight = summaries(r, live, pairs)
    print("fight", fight.shape, flush=True)
    rows = []
    refs = [
        ("move_next", "move"),
        ("expected", "move"),
        ("move_next", "expected"),
        ("innovation", "move"),
        ("move_next", "innovation"),
        ("innovation_next", "innovation"),
        ("innovation_next", "move_next"),
        ("score_next", "innovation_next"),
        ("fight", "move"),
        ("score", "move"),
        ("score", "fight"),
        ("fight_next", "move_next"),
        ("fight_next", "fight"),
        ("fight_next", "score"),
        ("score_next", "score"),
        ("score_next", "fight_next"),
        ("score_next", "move_next"),
    ]
    refs.extend(
        (key, key + "_" + ctrl)
        for key in ("fight_next", "score_next", "innovation_next")
        for ctrl in ("neutral", "same_side")
    )
    for split in ("maps", "teams", "extra"):
        use, pred = run(d, n, r, live, forms["move"], pairs, fight, killer, victim, targets, split)
        idx = r[use]
        cache = {}
        for j, task in enumerate(["plant", "win"]):
            y = targets[j][use]
            loss = {key: (v[:, j] - y) ** 2 for key, v in pred.items()}
            cache.update({task + "_" + k: v[:, j] for k, v in pred.items()})
            for scope, mask in {"all": idx >= 0, "outside_nuke": d["map"].to_numpy()[idx] != "nuke"}.items():
                if mask.all() and scope != "all":
                    continue
                diff = setup(d, idx[mask])
                for key, ref in refs:
                    net = loss[ref][mask] - loss[key][mask]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            model=key,
                            ref=ref,
                            n=mask.sum(),
                            rate=y[mask].mean(),
                            forecast=pred[key][mask, j].mean(),
                            brier=loss[key][mask].mean(),
                            baseline=loss[ref][mask].mean(),
                            **diff(net),
                        )
                    )
        np.savez_compressed(OUT / f"radarbridge-{split}-local.npz", r=idx, **cache)
        print(split, len(idx), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "radarbridge.csv", index=False)
    print(
        table.query(
            "scope=='all' and ((model=='score_next' and ref=='score') or "
            "(model=='innovation_next' and ref=='innovation') or (model=='move_next' and ref=='expected'))"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

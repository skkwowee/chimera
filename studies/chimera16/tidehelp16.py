"""What does a possible helper trade buy the hurt player's side?

One vote per eligible development injury. Same +24 tick spectator clocks
as shorehelp16, including prelandmark victim deaths. Discard plants at
or before this clock. Pool quiet eligible helpers. The unit is an injury,
not a helper link. Repeated injuries and outcomes can overlap. The shooter
and at least one eligible helper must survive through the landmark.
No later survival or event conditions enter selection or predictors.

Branches in the next two seconds are (0) neither side's qualifying kill,
(1) an eligible helper kills the shooter without trading this victim,
(2) an eligible helper trades the original victim, (3) the shooter kills
a helper without dying to an eligible helper. Helper kills take precedence
if both occur. Trades require the shooter first killed the victim with a
gun (possibly before the landmark), then died by gun to that helper within
128 ticks. Killers must survive their kill tick. Stop at round end.
Deficit is more deaths on the victim's side over the next 3 s, counting
all causes. Plant is a completed T plant within 15 s. Win means
the injured player's team wins the round.

Direct pools static helper readiness, spacing and proximity by strongest
and average values. It also uses current rosters, clock and directed
navigation distance to approximate radar site footprints, falling back
to straight-line distances for failed navigation snaps. No claim about
the carrier's path. Nearby adds radial map probes, earlier sightlines
and immediate helper movement. Recent projects the joint helper-shooter
rays using the last 125 ms. Wrong cycles headings among eligible helpers,
earlier projects heading measured at impact. All helper geometry and
event criteria follow shorehelp16. Smoke, flash and sight are estimates.

Each logistic refit excludes the test event, map and either team.
Mixed forecasts average the nearby model conditional on each possible
branch, weighted by precomputed branch probabilities for that test set.
Balance instead averages over three signs of the next casualty margin.
Chain integrates from predicted exchanges through casualty margin to
plant and win. Offset keeps the compact direct forecast, adding only
the change in expected outcome from switching its branch probabilities
to the augmented model's, clipping at zero and one. Actual branches
and casualty states enter conditional regressions on training rows only.
Positive gain improves on control. Branch Brier sums over four classes.
Series and event intervals resample whole groups, keeping forecasts fixed.
First uses only the earliest eligible injury per round. Trade calls use
the earliest score above threshold per round, breaking concurrent ties
by higher probability then slot order. Observed outcome groups describe
selection, not the effect of intervening. Exploratory, spectator only.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from exactbridge16 import partners
from gapradar16 import sites
from history16 import OUT, development
from pairpaths16 import graph
from refugegrid16 import read
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp, softmax
from shorehelp16 import features, select


def pressure(d, r, now):
    folder = Path.home() / ".awpy"
    meta = json.loads((folder / "maps/map-data.json").read_text())
    route = np.zeros((len(r), 2, 10))
    for name, idx in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        pos = now[idx, :, :3]
        error, node = tree.query(pos)
        for s, roots in enumerate(sites(name, tree.data, meta["de_" + name])):
            direct = cKDTree(tree.data[roots]).query(pos)[0]
            length = dijkstra(adj.T, indices=roots, min_only=True)[node]
            route[idx, s] = np.where((error < 180) & np.isfinite(length), np.maximum(direct, length), direct)
    live = now[:, :, 5] > 0
    access = np.exp(-route / 850) * live[:, None]
    atk, defense = access[:, :, :5], access[:, :, 5:]
    t, c = atk.sum(2), defense.sum(2)
    site = t.argmax(1)
    ix = np.arange(len(r))
    return np.column_stack(
        [
            t.max(1),
            t.min(1),
            c[ix, site],
            c[ix, 1 - site],
            atk.max((1, 2)),
            defense[ix, site].max(1),
            (t - c).max(1),
            (atk > 0.7).sum((1, 2)),
            (defense > 0.7).sum((1, 2)),
        ]
    )


def labels(d, z, q, allq, a, k, truth, first):
    events = np.load(OUT / "popfire-local.npz")["events"]
    deaths = events[(events[:, 5] == 1) & (events[:, 3] >= 0)]
    when = np.full((len(q), 10), 999, int)
    killer = np.full_like(when, -1)
    r = z["r"][q]
    cutoff = z["tick"][q] + 24
    for n, (row, tick) in enumerate(zip(r, cutoff, strict=True)):
        low, high = np.searchsorted(deaths[:, 0], [row, row + 1])
        _, stamp, i, j, gun, _, _ = deaths[low:high].T
        dt = stamp - tick
        ok = (dt > 0) & (dt <= 192)
        when[n, j[ok]] = dt[ok]
        killer[n, j[ok]] = np.where(gun[ok] == 1, i[ok], -1)
    p = np.searchsorted(q, allq)
    assert np.array_equal(q[p], allq)
    fall = (when[p, k] <= 128) & (killer[p, k] == a) & (when[p, a] > when[p, k])
    frag = np.maximum.reduceat(truth["frag"], first)
    trade = np.maximum.reduceat(truth["trade"], first)
    loss = np.maximum.reduceat(fall, first)
    ret = np.maximum.reduceat(truth["reply"], first)
    np.testing.assert_array_equal(
        frag, np.maximum.reduceat((when[p, a] <= 128) & (killer[p, a] == k) & (when[p, k] > when[p, a]), first)
    )
    cls = np.select([trade, frag, loss], [2, 1, 3], default=0)
    side = z["j"][q] // 5
    dead = when <= 192
    deficit = (dead * np.where(np.arange(10) // 5 == side[:, None], 1, -1)).sum(1)
    plant = z["plant"][q]
    assert np.all(plant > cutoff)
    win = d.win.to_numpy()[r] == (side == 0)
    y = dict(deficit=deficit > 0, plant=(plant <= cutoff + 15 * 64), win=win)
    return (
        cls,
        y,
        dict(exchange=ret, trade=trade, loss=loss, frag=frag, positive=deficit < 0, short=z["remaining"][q] < 216),
    )


def build(d):
    z = read()
    pos, r, q, a, v, k, ix, fired, steps, truth, extras, sub = select(z)
    models, motion = features(d, z, pos, r, q, a, v, k, ix, fired, steps, sub)
    keep = z["plant"][q] > z["tick"][q] + 24
    models = {name: x[keep] for name, x in models.items()}
    truth = {name: x[keep] for name, x in truth.items()}
    sub = {name: x[keep] for name, x in sub.items()}
    allq, aa, kk = q[keep], a[keep], k[keep]
    q, first = np.unique(allq, return_index=True)
    n = np.diff(np.r_[first, len(allq)])
    r = z["r"][q]
    a = z["i"][q]
    v = z["j"][q]
    cls, y, extra = labels(d, z, q, allq, aa, kk, truth, first)
    now = pos[24][q]
    live = now[:, :, 5] > 0
    ticks = z["tick"][q] + 24
    seconds = (ticks - z["start"][q]) / 64
    own = np.arange(10) // 5 == v[:, None] // 5
    side = v < 5

    def pair(x):
        return np.c_[(x * own * live).sum(1), (x * ~own * live).sum(1)]

    def peak(x):
        return np.maximum.reduceat(x, first, axis=0)

    def mean(x):
        return np.add.reduceat(x, first, axis=0) / n[:, None]

    hold = pressure(d, r, now)
    count = pair(live)
    hp = pair(now[:, :, 5])
    gear = pair(now[:, :, 7])
    balance = (count[:, 0] - count[:, 1]) * 5 / count.sum(1)
    urgent = np.exp((seconds - 115) / 18)
    idx = np.arange(len(q))
    hp_margin = (hp[:, 0] - hp[:, 1]) / count.sum(1)
    local = np.c_[
        count,
        count == 1,
        hp,
        gear,
        pair(now[:, :, 6]),
        pair((now[:, :, 8] > 0) & (now[:, :, 9] == 0)),
        balance,
        hp_margin,
        side,
        seconds,
        urgent,
        urgent * side,
        hold,
        hold[:, [0, 2, 4, 5, 6]] * side[:, None],
        now[idx, a, 5],
        now[idx, a, 7],
        now[idx, a, 8].clip(0, 30),
        now[idx, a, 9],
        now[idx, v, 5],
        sub["early_loss"][first],
        sub["still_live"][first],
        z["dmg"][q],
        n,
    ]
    # Explicit feature offsets refer to shorehelp's direct and response blocks.
    direct = models["direct"]
    assert direct.shape[1] == 47, direct.shape
    proximity = np.exp(-direct[:, 20] / 650)
    aligned = direct[:, 25]
    np.testing.assert_allclose(aligned, np.exp(-direct[:, 24] / 10), rtol=1e-5)
    compact = np.c_[
        proximity,
        aligned,
        direct[:, [4, 5, 7, 22, 23, 28, 29, 30, 33, 34, 35, 36, 37, 39, 40, 41, 42]],
        proximity * aligned,
        proximity * direct[:, 30],
    ]
    direct = np.c_[local, peak(compact), mean(compact[:, [0, 1, 2, 3]])]
    detail = models["response"][:, 47:]
    nearby = np.c_[direct, peak(detail), mean(detail[:, [0, 1, 2, 3, -4, -2]])]
    forms = dict(direct=direct, nearby=nearby)
    for mode in ("recent", "wrong", "earlier"):
        paths = models[mode][:, -6:]
        forms[mode] = np.c_[
            nearby,
            peak(paths),
            mean(paths[:, [3, 4]]),
            peak(paths[:, 3] * proximity),
            peak(paths[:, 3] * proximity * aligned),
        ]
    masks = dict(
        all=np.ones(len(r), bool),
        multiple=n > 1,
        early_loss=sub["early_loss"][first],
        still_live=sub["still_live"][first],
        blocked=~peak(~sub["blocked"]),
        projected=peak(sub["projected"]),
        T=side,
        CT=~side,
    )
    seq = np.lexsort((v, a, ticks, r))
    first_round = seq[np.unique(r[seq], return_index=True)[1]]
    masks["first"] = np.zeros(len(q), bool)
    masks["first"][first_round] = True
    print(
        "size",
        len(r),
        np.bincount(cls),
        {k: v.sum() for k, v in y.items()},
        {k: m.sum() for k, m in masks.items()},
        flush=True,
    )
    print("widths", {k: x.shape for k, x in forms.items()}, flush=True)
    return r, q, cls, y, extra, forms, masks, seconds, a, v


def fit_heads(x, tr, te, y, outcome, bridge=False, condition=None):
    # One solver, separate coefficients and log loss for each target.
    mean = x[tr].mean(0)
    sd = x[tr].std(0).clip(0.08)
    z = np.c_[np.ones(len(x)), (x - mean) / sd]
    design = z[tr]
    target = y[tr]
    prior = np.log(target.mean(0) / (1 - target.mean(0)))
    if bridge:
        design = np.c_[design, 4 * outcome[tr, 1:]]
    else:
        prior = np.r_[prior, np.log(outcome[tr].mean(0))]
    if condition is not None:
        design = np.c_[design, 4 * condition[tr, 1:]]
    l2 = np.eye(design.shape[1]) * 120
    l2[0, 0] = 0
    pre = np.linalg.inv(np.linalg.cholesky(0.15 * design.T @ design + l2)).T
    a = design @ pre
    reg = pre.T @ l2 @ pre
    count = y.shape[1]
    ok = outcome[tr]

    def fn(w):
        coef = w.reshape(a.shape[1], -1)
        v = a @ coef + prior
        p = v[:, :count]
        rw = reg @ coef
        value = np.logaddexp(0, p).sum() - (p * target).sum() + 0.5 * (coef * rw).sum()
        grad = expit(p) - target
        if not bridge:
            g = v[:, count:]
            den = logsumexp(g, axis=1)
            value += den.sum() - (g * ok).sum()
            grad = np.column_stack([grad, np.exp(g - den[:, None]) - ok])
        return value, (a.T @ grad + rw).ravel()

    result = minimize(
        fn,
        np.zeros(a.shape[1] * len(prior)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=90, ftol=1e-8, gtol=1e-5),
    )
    assert result.success and np.max(abs(result.jac)) < 0.1, (result.message, np.max(abs(result.jac)))
    coef = pre @ result.x.reshape(a.shape[1], -1)
    scores = z[te] @ coef[: z.shape[1]] + prior
    if bridge:
        size = outcome.shape[1]
        return expit(scores[:, None, :] + (4 * np.eye(size)[:, 1:] @ coef[-(size - 1) :])[None])
    if condition is not None:
        size = condition.shape[1]
        branch = scores[:, None, :] + (4 * np.eye(size)[:, 1:] @ coef[-(size - 1) :])[None]
        return softmax(branch[:, :, count:], axis=2)
    return expit(scores[:, :count]), softmax(scores[:, count:], axis=1)


def compare_models(d, r, forms, cls, y, extra, masks):
    splits = list(partners(d, r, 0, "both", True))
    values = np.column_stack(list(y.values())).astype(float)
    outcome = np.eye(4)[cls]
    net = np.eye(3)[y["deficit"].astype(int) + 2 * extra["positive"]]

    def run(key):
        if key == "balance":
            payout = np.full((len(r), 3, len(y) - 1), np.nan)
            paths = np.full((len(r), 4, 3), np.nan)
            modeled = np.full((len(r), 3), np.nan)
            for tr, te in splits:
                payout[te] = fit_heads(forms["nearby"], tr, te, values[:, 1:], net, True)
                paths[te] = fit_heads(forms["nearby"], tr, te, values[:, :0], net, condition=outcome)
                _, modeled[te] = fit_heads(forms["nearby"], tr, te, values[:, :0], net)
            print("balance ready", flush=True)
            return key, (payout, paths, modeled)
        if key == "surface":
            val = np.full((len(r), 4, len(y)), np.nan)
            for tr, te in splits:
                val[te] = fit_heads(forms["nearby"], tr, te, values, outcome, True)
            assert np.isfinite(val).all()
            print(key, "ready", flush=True)
            return key, val
        p = np.full(values.shape, np.nan)
        b = np.full(outcome.shape, np.nan)
        for tr, te in splits:
            p[te], b[te] = fit_heads(forms[key], tr, te, values, outcome)
        # Previously killed by this shooter -> fast helper kill is
        # necessarily a trade only until death+128, so preserve class 1.
        b[~masks["early_loss"] & ~masks["still_live"], 2] = 0
        b /= b.sum(1, keepdims=True)
        assert np.isfinite(p).all() and np.isfinite(b).all()
        print(key, ((values - p) ** 2).mean(0), ((outcome - b) ** 2).sum(1).mean(), flush=True)
        return key, (p, b)

    with ThreadPoolExecutor(max_workers=2) as workers:
        fitted = dict(workers.map(run, ["balance", "surface", *forms]))
    value = fitted.pop("surface")
    payout, paths, modeled = fitted.pop("balance")

    def decode(probs):
        marg = (payout * probs[:, :, None]).sum(1)
        return dict(win=marg[:, 1], plant=marg[:, 0], deficit=probs[:, 1])

    forecasts = {"balance": decode(modeled)}
    for key, (direct, b) in fitted.items():
        mixed = (value * b[:, :, None]).sum(1)
        forecasts["chain_" + key] = decode((paths * b[:, :, None]).sum(1))
        forecasts[key] = dict(zip(y, direct.T))
        forecasts["mix_" + key] = dict(zip(y, mixed.T))
        forecasts[key]["branches"] = b
        forecasts[key]["trade"] = b[:, 2]
        print("mix", key, ((values - mixed) ** 2).mean(0), flush=True)
    # Hold the direct prediction fixed. Only change the branch weights
    # in the common nearby outcome model. No future class is observed.
    for key in ("nearby", "recent", "earlier", "wrong"):
        forecasts["offset_" + key] = {
            task: np.clip(
                forecasts["direct"][task] + forecasts["mix_" + key][task] - forecasts["mix_direct"][task], 0, 1
            )
            for task in y
        }
    return forecasts


def report(d, r, q, cls, y, extra, forms, masks, seconds, a, v):
    forecasts = compare_models(d, r, forms, cls, y, extra, masks)
    frame = d.iloc[r].reset_index(drop=True)
    rows = []
    for name, mask in masks.items():
        rows.append(
            dict(
                section="sample",
                scope=name,
                n=mask.sum(),
                rounds=len(set(r[mask])),
                series=frame.series[mask].nunique(),
                **{k: v[mask].sum() for k, v in {**y, **extra}.items()},
            )
        )
    for j in range(4):
        ix = cls == j
        for key in y:
            rows.append(
                dict(
                    section="outcome_only",
                    scope="all",
                    branch=j,
                    n=ix.sum(),
                    outcome=key,
                    observed=y[key][ix].mean(),
                    expected=forecasts["nearby"][key][ix].mean(),
                )
            )
    truth = {**y, "trade": extra["trade"], "branches": np.eye(4)[cls]}
    for key, target in truth.items():
        pairs = [("direct", "recent"), ("nearby", "recent"), ("wrong", "recent"), ("earlier", "recent")]
        if key in y:
            pairs.extend(
                [
                    ("nearby", "mix_nearby"),
                    ("recent", "mix_recent"),
                    ("nearby", "mix_recent"),
                    ("mix_nearby", "mix_recent"),
                    ("mix_wrong", "mix_recent"),
                    ("nearby", "balance"),
                    ("balance", "chain_recent"),
                    ("nearby", "chain_recent"),
                    ("chain_wrong", "chain_recent"),
                    ("direct", "chain_recent"),
                    ("direct", "mix_recent"),
                    ("direct", "offset_recent"),
                    ("offset_nearby", "offset_recent"),
                    ("offset_wrong", "offset_recent"),
                    ("offset_earlier", "offset_recent"),
                ]
            )
        for ref, model in pairs:
            old, new = forecasts[ref][key], forecasts[model][key]
            assert np.isfinite(new).all() and ((new >= 0) & (new <= 1)).all()
            err1 = ((target - old) ** 2).reshape(len(r), -1).sum(1)
            err2 = ((target - new) ** 2).reshape(len(r), -1).sum(1)
            for scope, m in masks.items():
                if scope != "all" and (ref, model) not in [
                    ("nearby", "recent"),
                    ("wrong", "recent"),
                    ("nearby", "mix_recent"),
                    ("balance", "chain_recent"),
                    ("direct", "offset_recent"),
                    ("offset_nearby", "offset_recent"),
                ]:
                    continue
                ci = compare(frame[m], (err1 - err2)[m], np.full(m.sum(), 1 / m.sum()))
                rows.append(
                    dict(
                        section="brier",
                        scope=scope,
                        outcome=key,
                        n=m.sum(),
                        control=ref,
                        model=model,
                        observed=target[m].mean() if target.ndim == 1 else np.nan,
                        expected=new[m].mean() if target.ndim == 1 else np.nan,
                        baseline=err1[m].mean(),
                        brier=err2[m].mean(),
                        gain=(err1[m] - err2[m]).mean(),
                        **ci,
                    )
                )
    for model in ["nearby", "recent", "mix_recent", "balance", "chain_recent", "offset_recent"]:
        for key, score in forecasts[model].items():
            if key == "branches":
                continue
            for b in range(5):
                mask = np.minimum((score * 5).astype(int), 4) == b
                if mask.any():
                    rows.append(
                        dict(
                            section="calibration",
                            scope="all",
                            outcome=key,
                            n=mask.sum(),
                            model=model,
                            lower=b / 5,
                            observed=truth[key][mask].mean(),
                            expected=score[mask].mean(),
                        )
                    )
    # Where does the corrected probability point? No future event in
    # this grouping. Keep only one clock per round per sign.
    shift = forecasts["offset_recent"]["win"] - forecasts["direct"]["win"]
    for direction, mask in [("higher", shift >= 0.02), ("lower", shift <= -0.02)]:
        ids = np.flatnonzero(mask)
        order = ids[np.lexsort((v[ids], a[ids], -np.abs(shift[ids]), seconds[ids], r[ids]))]
        ix = order[np.unique(r[order], return_index=True)[1]]
        if len(ix) > 1:
            resid = y["win"][ix].astype(float) - forecasts["direct"]["win"][ix]
            ci = compare(frame.iloc[ix], resid, np.full(len(ix), 1 / len(ix)))
            rows.append(
                dict(
                    section="shift",
                    scope=direction,
                    model="offset_recent",
                    outcome="win",
                    n=len(ix),
                    positives=y["win"][ix].sum(),
                    baseline=forecasts["direct"]["win"][ix].mean(),
                    observed=y["win"][ix].mean(),
                    expected=forecasts["offset_recent"]["win"][ix].mean(),
                    residual=resid.mean(),
                    **ci,
                )
            )
    # First qualifying round call, highest score if two impacts coincide.
    for model in ["direct", "nearby", "recent", "wrong"]:
        score = forecasts[model]["trade"]
        for thresh in (0.15, 0.25, 0.4):
            ids = np.flatnonzero(score >= thresh)
            order = ids[np.lexsort((v[ids], a[ids], -score[ids], seconds[ids], r[ids]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            if not len(ix):
                continue
            for key, tag in [("trade", model), ("win", "mix_" + model), ("deficit", "mix_" + model)]:
                rows.append(
                    dict(
                        section="trade_calls",
                        scope="all",
                        outcome=key,
                        n=len(ix),
                        model=model,
                        lower=thresh,
                        observed=truth[key][ix].mean(),
                        positives=truth[key][ix].sum(),
                        expected=forecasts[tag][key][ix].mean(),
                    )
                )
            if model == "recent" and thresh == 0.25:
                # Representative forecasts near the mean of this bin,
                # then illustrate the differing outcomes retrospectively.
                for label in (0, 1):
                    sel = ix[extra["trade"][ix] & (y["win"][ix] == label)]
                    if not len(sel):
                        continue
                    j = sel[np.argmin(abs(score[sel] - score[ix].mean()))]
                    print(
                        "example",
                        frame.iloc[j].to_dict(),
                        q[j],
                        seconds[j],
                        a[j],
                        v[j],
                        score[j],
                        forecasts["mix_recent"]["win"][j],
                        y["win"][j],
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tidehelp.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.section == "brier") & (table.scope == "all") & (table.control == "nearby"),
            ["outcome", "model", "brier", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


def main():
    d = development()[0]
    report(d, *build(d))


if __name__ == "__main__":
    main()

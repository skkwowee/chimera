"""Stolzite. Remove the rare-event floor from Wulfenite's death forecasts.

Development only. Wulfenite quiet readings require no currently aligned
helper and no teammate damage to this rival for 32 ticks. Every trader
and rival is alive with their static line blocked. The next aligned
helper must appear at +8 or +16 ticks before a trader turn, either death,
a trader opening or round end. Compare movement with a frozen camera
against no projection and a model also using camera drift. Geometry is
spectator information and does not identify intent or perception.

Rival means rival death first through +32 ticks. Same is a subset where
the first newly aligned helper kills that rival. Fall means that helper
dies strictly after its alignment and before the competing event within
the same 32 ticks. A later rival death may still count under rival.
Evaluate marginal binary forecasts separately. Labels never feed inputs.

Old bounds ridge predictions to [.005,.995]. Direct only clips to valid
probabilities. Scale matches mean direct risk to training prevalence
using three inner held-series folds for the calibration denominator.
Stage combines predicted frozen-camera and camera-required alignment
risks with training-only death rates given each branch, adding 20
prior observations at the marginal rate. Structural zeros apply to
same and fall without an alignment. Legacy uses old clipping on the
branches. Cstage calibrates the branch predictions before mixing.
Pool learns smoothed death frequencies by inner cross-fit alignment
risk bins, ignoring which branch alignment takes. All variants exclude
the outer test rows throughout training. Log loss is reported with a
numerical epsilon only. Intervals resample series at fixed predictions.
Two complete evaluations share a single in-memory development demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wulfenitevalue16 as w
from wulfenitevalue16 import a, ar, bu, c, m, p, q, v

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-stolziteview.csv"
REPORT = q.OUT / "stolziteview.csv"
TARGETS = ("rival", "same", "fall")


def outcomes(events, z, r, b, detail, branch, cause, dt, support):
    ids, ev = c.window(events, z["r"], z["t"], 32)
    _, tick, src, dst, gun, kind, hp = ev.T
    death = np.full((len(z["r"]), 10), 999)
    ok = (dst >= 0) & (kind == 1)
    np.minimum.at(death, (ids[ok], dst[ok]), tick[ok] - z["t"][ids[ok]])
    selected = detail["chosen"]
    rival = cause == 3
    same = rival & (branch > 0) & (selected == support["killer"])
    when = death[r, selected]
    fall = (branch > 0) & (when <= 32) & (when > detail["time"]) & (when < dt)
    assert not (same & fall).any()
    assert np.array_equal(rival, death[r, b] == np.where(rival, dt, -1))
    return np.c_[rival, same, fall, branch == 1, branch == 2].astype(float), when


def transfer(x, stats):
    # Match Pyromorphite ridge statistics, with no bounds on the raw fit.
    n = x.shape[1] + 1
    mean = stats[0, 1:] / stats[0, 0]
    scale = np.sqrt(np.maximum(0, np.diag(stats)[1:n] / stats[0, 0] - mean[: n - 1] ** 2)).clip(0.12)
    product = (stats[1:n, 1:] - np.outer(mean[: n - 1], stats[0, 1:])) / scale[:, None]
    mat = product[:, : n - 1] / scale[None, :] + 250 * np.eye(n - 1)
    alpha = np.linalg.solve(mat, product[:, n - 1 :]) / scale[:, None]
    return x @ alpha + (mean[n - 1 :] - mean[: n - 1] @ alpha)


def branch_matrix(probs):
    raw = probs[:, 3:]
    fixed = raw / raw.sum(1, keepdims=True).clip(1)
    return np.column_stack((1 - fixed.sum(1), fixed))


def stage_rates(y):
    state = branch_matrix(y)
    counts = state.sum(0)
    totals = state.T @ y[:, :3]
    price = (totals + 20 * y[:, :3].mean(0)) / (counts[:, None] + 20)
    price[0, 1:] = 0
    return price


def forecast(x, y, demo, fold, cv):
    moments = p.summarise(x, y, demo, np.ones(len(y), bool))
    names = ("prior", "old", "direct", "scale", "legacy", "stage", "cstage", "pool")
    out = {name: np.zeros((len(y), 3)) for name in names}
    for train, test in zip(*cv, strict=True):
        assert not (train & test).any()
        keep = train[demo]
        hold = test[demo]
        if not hold.any():
            continue
        obs = y[keep]
        price = stage_rates(obs)
        raw = transfer(x[hold], moments[train].sum(0))
        legacy = raw.clip(0.005, 0.995)
        pred = raw.clip(0, 1)
        oof = np.zeros_like(y)
        for i in range(3):
            valid = train & (fold == i)
            chosen = valid[demo]
            if chosen.any():
                oof[chosen] = transfer(x[chosen], moments[train & ~valid].sum(0)).clip(0, 1)
        table = oof[keep]
        mean = obs.mean(0)
        adjusted = (pred * (mean / table.mean(0).clip(1e-8))).clip(0, 1)
        out["prior"][hold] = mean[:3]
        out["old"][hold] = legacy[:, :3]
        out["direct"][hold] = pred[:, :3]
        out["scale"][hold] = adjusted[:, :3]
        out["legacy"][hold] = branch_matrix(legacy) @ price
        out["stage"][hold] = branch_matrix(pred) @ price
        out["cstage"][hold] = branch_matrix(adjusted) @ price

        def risk_bucket(a):
            return np.searchsorted([0.02, 0.08, 0.2, 0.5], a[:, 3:].sum(1))

        train_bin = risk_bucket(table)
        test_bin = risk_bucket(pred)
        counts = np.bincount(train_bin, minlength=5)
        total = np.column_stack([np.bincount(train_bin, weights=v, minlength=5) for v in obs[:, :3].T])
        rates = (total + 20 * mean[:3]) / (counts[:, None] + 20)
        out["pool"][hold] = rates[test_bin]
    assert all(np.isfinite(a).all() and a.min() >= -1e-12 and a.max() <= 1 + 1e-12 for a in out.values())
    return out


def evaluate_split(out, sub, split, groups, y, raw):
    losses = {k: (a - y[:, :3]) ** 2 for k, a in raw.items()}
    comparisons = {
        "direct": ["old", "prior", "base_direct"],
        "scale": ["direct", "prior"],
        "stage": ["direct", "scale", "legacy", "base_stage", "prior", "both_stage"],
        "cstage": ["stage", "scale", "prior", "base_cstage", "both_cstage"],
        "pool": ["stage", "prior", "direct", "cstage", "base_pool"],
    }
    for scope, mask in groups.items():
        ids = np.flatnonzero(mask)
        stats = []
        differences = []
        for name, alts in comparisons.items():
            for ref in alts:
                if scope != "all" and (name, ref) not in (
                    ("direct", "old"),
                    ("stage", "direct"),
                    ("stage", "prior"),
                    ("stage", "base_stage"),
                    ("cstage", "scale"),
                    ("pool", "stage"),
                ):
                    continue
                for k, label in enumerate(TARGETS):
                    score = losses[name][ids, k]
                    base = losses[ref][ids, k]
                    outcome = y[ids, k]
                    risk = raw[name][ids, k]
                    differences.append(base - score)
                    stats.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=label,
                            model=name,
                            ref=ref,
                            n=len(ids),
                            score=score.mean(),
                            base=base.mean(),
                            gain=differences[-1].mean(),
                            forecast=risk.mean(),
                            observed=outcome.mean(),
                            positive=outcome.sum(),
                        )
                    )
        ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), np.column_stack(differences))
        for i, line in enumerate(stats):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def calibration(out, sub, z, r, b, y, raw, dt, when, detail):
    for model, pred in raw.items():
        for i, key in enumerate(TARGETS):
            outcome = y[:, i]
            estim = pred[:, i]
            clipped = estim.clip(1e-8, 1 - 1e-8)
            loss = -(outcome * np.log(clipped) + (1 - outcome) * np.log1p(-clipped))
            bins = np.searchsorted([0.001, 0.005, 0.01, 0.025, 0.05, 0.10], estim)
            gap = outcome - estim
            ece = np.abs(np.bincount(bins, weights=gap)).sum() / len(outcome)
            band = c.intervals(sub, np.ones(len(outcome)), gap[:, None])
            out.append(
                dict(
                    split="calibration",
                    scope="all",
                    task=key,
                    model=model,
                    n=len(outcome),
                    positive=outcome.sum(),
                    forecast=estim.mean(),
                    observed=outcome.mean(),
                    log_loss=loss.mean(),
                    ece=ece,
                    score=(gap**2).mean(),
                    series_low=band["series_low"][0],
                    series_high=band["series_high"][0],
                    zero_misses=((estim <= 0) & (outcome > 0)).sum(),
                )
            )
            if model not in ("direct", "stage", "cstage", "pool"):
                continue
            for cut in (0.005, 0.01, 0.025, 0.05, 0.10):
                ids = np.flatnonzero(estim >= cut)
                if len(ids) < 8:
                    continue
                ids = ids[np.lexsort((-estim[ids], z["t"][r[ids]], z["r"][r[ids]]))]
                ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
                if len(ids) < 8:
                    continue
                yes = ids[outcome[ids] == 1]
                eta = when if key == "fall" else dt
                band = c.intervals(sub.iloc[ids], np.ones(len(ids)), outcome[ids, None])
                out.append(
                    dict(
                        split="alert",
                        scope="first",
                        task=key,
                        model=model,
                        n=len(ids),
                        positive=len(yes),
                        observed=len(yes) / len(ids),
                        forecast=estim[ids].mean(),
                        cut=cut,
                        lead=np.median(eta[yes]) / 64 if len(yes) else None,
                        series_low=band["series_low"][0],
                        series_high=band["series_high"][0],
                    )
                )
    for i, key in enumerate(TARGETS):
        for correct in (True, False):
            candidates = np.flatnonzero((y[:, i] == correct) & (detail["chosen"] >= 0))
            if not len(candidates):
                continue
            k = candidates[raw["stage"][candidates, i].argmax()]
            f = sub.iloc[k]
            print(
                "case",
                key,
                correct,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader helper foe",
                z["b"][r[k]],
                detail["chosen"][k],
                b[k],
                "time dt fall",
                detail["time"][k],
                dt[k],
                when[k],
                "direct stage pool",
                np.round([raw[name][k, i] for name in ("direct", "stage", "pool")], 4),
            )


def evaluate(pack, dest):
    started = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, _ = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    data, support = v.align(frame, z, bank, events, r, b, features, sets)
    projected, branch, detail = w.lanes(frame, z, bank, r, b, dt, sets, support)
    full, fall = outcomes(events, z, r, b, detail, branch, cause, dt, support)
    use = sets["quiet_off"]
    y = full[use]
    sub = frame.iloc[r[use]].reset_index(drop=True)
    groups = dict(
        all=np.ones(len(y), bool),
        first=sets["first"][use],
        untouched=sets["untouched"][use],
        closed=(~detail["origin"] & detail["active"])[use],
    )
    print("counts", len(y), y.sum(0), round(time.monotonic() - started, 1))
    base = data["present"]
    move = np.c_[base, projected["move"]]
    both = np.c_[move, projected["both"]]
    tables = {}
    for name, features in (("base_", base), ("", move), ("both_", both)):
        tables[name] = bu.shared({"x": features[use]}, np.empty((len(y), 0)))[0]
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[use][ix]
    series = pd.factorize(frame.series.to_numpy()[idx])[0]
    folds = np.random.default_rng(16).permutation(series.max() + 1)[series] % 3
    assert demo.max() == len(idx) - 1
    out = []
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r[use]])
        raw = {}
        for prefix, x in tables.items():
            predictions = forecast(x, y, demo, folds, plan)
            raw.update(
                {
                    prefix + key: val
                    for key, val in predictions.items()
                    if not prefix or key in ("direct", "stage", "cstage", "pool")
                }
            )
        evaluate_split(out, sub, split, groups, y, raw)
        print(
            split,
            round(time.monotonic() - started, 1),
            {k: round(float(((a[:, 0] - y[:, 0]) ** 2).mean()), 7) for k, a in raw.items()},
        )
        if split == "strict":
            small = {k: detail[k][use] for k in ("chosen", "time")}
            calibration(out, sub, z, r[use], b[use], y, raw, dt[use], fall[use], small)
    result = pd.DataFrame(out)
    assert not result.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    result.to_csv(dest, index=False, float_format="%.9f")
    print(len(result), round(time.monotonic() - started, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *a.scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()

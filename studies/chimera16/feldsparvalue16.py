"""Feldspar. Price damaged and well-equipped survivors symmetrically.

Primary. Against Tactical on 13905 no-screen +32 friendly clocks test
Balance, a common price per wounded player and per healthy armored
player carrying >=3200 in equipment, applied with opposite signs on
the two sides. Use friendly telemetry at the clock and integrate over
predicted enemy counts, using the same buy and opponent estimates as
Epidote. Share the ridge prior and coefficients across all rounds,
including pistols. No bypass for any weapon or round. Baseline Tactical
instead uses Inferred on rounds 1 and 13 and Joint elsewhere plus the
same fixed tactical log odds adjustment. No held estimates enter fits.
The tactical offset is applied once after marginalization.

Controls. Joint uses enemy counts alone, independent allows each side
its own coefficients, own updates only friendly counts. Pool adds
a ridge-regularized pistol-specific slope for the number alive on
each team to Joint. Equal applies the same likelihood to every live
opponent within a purchase tier. Credit excludes friendly shot
histories, Earlier moves them earlier at inference. Public conditioning
via the kill feed is inherited from Epidote. No hidden enemy data are
used as features at inference. Per-side no-screen selection is based
on a replay visibility estimate, not the actual human screen.

Exploratory follow-up. In the initial audit, no sampled pistol opponent
was stocked, yet predicted stock averaged 2.6 percent. Estimate a pooled
reference distribution of health and stock by buy tier, with pistol
rounds shrunk toward their tier by 16 survivor observations. Replace
the two status counts by deviations from training-expected counts at
that side's tier. Fit shared effects (Surprise), separate effects
(Residual) and enemy-only effects (Innovation). Keep pistol predictions
for every state. Tune intercepts of the conditional opponent models
on their own training data for pooled vs pistol rounds, regularized
with 16 observations at the initial fitted mean. No outcomes used in
this recalibration other than training health and stock. Raw ignores
that adjustment. No adjustment to the cached tactical offset. Unlike
neutral this scheme retains both health and equipment on pistols.

The same audit motivated a coarser reference. Reset and Separate
center the status counts by typical frequencies for pistol starts
and for ordinary rounds, keeping economic differences within each
regime. Shrink the reset frequencies toward the ordinary frequencies
with 16 observations. Separate prices each team independently.
Stock_only drops health deviations and Armored additionally counts
friendly armor on surviving players. Reset_raw skips recalibration.
These exploratory comparisons follow the weaker first-pause results
of fine-grained tier centering. No held predictions or rates enter
any fit, but design selection is not covered by reported intervals.

Armored attribution controls. Alone removes the entire enemy status
term but retains public buy estimates. Common drops firing information
from the individual model. Old shifts the full model's firing inputs.
Uniform redistributes probabilities across living opponents within
each buy tier to preserve expected status totals. These controls are
computed with the same calibration procedure as Armored. No_delta
removes the tactical log-odds increment. Half averages Separate with
Armored on the probability scale to test armor sensitivity.

First is the earliest eligible pause for each team-round. Refits
overlap. Bootstrap by series on fixed predictions does not account
for repeated development optimization. Audit survivor stock and
wound forecasts on the same partitions with equal weight per clock.
"""

import numpy as np
import pandas as pd
from epidotevalue16 import (
    OUT,
    SPLITS,
    development,
    evaluate,
    features,
    first,
    integrate,
    load,
    logistic,
    models,
    outcomes,
    scale,
    target,
)
from scipy.special import expit, logit


def friendly(z):
    kills = []
    state = []
    for h in range(4):
        with np.load(OUT / f"dahliagrid-{h}-local.npz") as data:
            kills.append(data["kills"])
            state.append(data["x"][:, 7, :, 5:8])
    k = pd.MultiIndex.from_arrays(np.concatenate(kills)[:, :2].T)
    usable = ~k.duplicated(keep=False)
    idx = k[usable].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - 32]))
    assert idx.min() >= 0
    hp, armor, gear = np.concatenate(state)[
        np.flatnonzero(usable)[idx, None], z["side"][:, None] * 5 + np.arange(5)
    ].transpose(2, 0, 1)
    np.testing.assert_array_equal((hp > 0).sum(1), z["counts"][:, 0])
    return ((hp > 0) & (armor > 0)).sum(1).astype("f"), np.c_[
        ((hp > 0) & (hp <= 50)).sum(1), ((hp > 50) & (armor > 0) & (gear >= 3200)).sum(1)
    ].astype("f")


def adjust(train, held, prior, labels, p0, p1):
    result = held.copy()
    sample = train[np.arange(len(train)), prior.argmax(1)]
    for pistol in (False, True):
        for k in (0, 1):
            valid = (p0 == pistol) & ((k == 0) | (labels[:, 0] == 0))
            prob = sample[valid, k] if k == 0 else sample[valid, k] / (1 - sample[valid, 0]).clip(1e-7)
            target = (labels[valid, k].sum() + 16 * prob.mean()) / (len(prob) + 16)
            logits = logit(prob.clip(1e-6, 1 - 1e-6))
            lo, hi = -12.0, 12.0
            for _ in range(20):
                mid = (lo + hi) / 2
                if expit(logits + mid).mean() < target:
                    lo = mid
                else:
                    hi = mid
            sel = p1 == pistol
            h = held[sel, :, k]
            if k == 1:
                h = h / (1 - held[sel, :, 0]).clip(1e-7)
            result[sel, :, k] = expit(logit(h.clip(1e-6, 1 - 1e-6)) + mid)
            if k == 1:
                result[sel, :, k] *= 1 - result[sel, :, 0]
    return result


def deviation(z, tr, te, buy, ours, actual, x, win, pistol, armored):
    ownbuy = np.searchsorted([2400, 4000], z["ledger"][:, -4], side="right")
    label = buy.argmax(1)
    n, m = z["counts"][:, :2].T
    assert np.all(label[pistol & tr] == 0) and np.all(ownbuy[pistol] == 0)
    group = buy[tr]
    center = (group.T @ actual[tr]) / (group.T @ m[tr])[:, None]
    use = tr & pistol
    light = (actual[use].sum(0) + 16 * center[0]) / (m[use].sum() + 16)
    av = np.where(pistol[:, None, None], light, center).astype("f")
    own = (ours - n[:, None] * av[np.arange(len(m)), ownbuy]).astype("f")
    enemy = (actual[tr] - m[tr, None] * av[tr, label[tr]]).astype("f")
    law = {}
    for k in ("surprise", "residual", "innovation"):
        design = np.c_[x, 3 * own] if k == "residual" else x
        d = design.shape[1]
        delta = own if k == "surprise" else np.zeros_like(own)
        w = logistic(np.c_[design[tr], 4 * group, 3 * (enemy - delta[tr])], win[tr])
        offset = (
            (design[te] @ w[:d] - 3 * delta[te] @ w[-2:])[:, None]
            + 4 * w[None, d : d + 3]
            - 3 * m[te, None] * (av[te] @ w[-2:])
        )
        law[k] = expit(offset[:, :, None, None] + np.stack(np.indices((6, 6)), 2) @ (3 * w[-2:]))
    regular = tr & ~pistol
    center = actual[regular].sum(0) / m[regular].sum()
    light = (actual[use].sum(0) + 16 * center) / (m[use].sum() + 16)
    typical = np.where(pistol[:, None], light, center).astype("f")
    own = (ours - n[:, None] * typical).astype("f")
    enemy = (actual[tr] - m[tr, None] * typical[tr]).astype("f")
    for k in ("reset", "separate", "stock_only", "armored", "alone"):
        include = np.array([int(k != "stock_only"), 1], dtype="f") * int(k != "alone")
        design = x
        delta = own
        if k in ("separate", "armored", "alone"):
            delta = np.zeros_like(own)
            design = np.c_[x, 3 * own]
        if k in ("armored", "alone"):
            design = np.c_[design, 2 * (armored - 0.75 * n)].astype("f")
        d = design.shape[1]
        w = logistic(np.c_[design[tr], 4 * group, 3 * (enemy - delta[tr]) * include], win[tr])
        b = 3 * w[-2:] * include
        offset = (design[te] @ w[:d] - (delta[te] + m[te, None] * typical[te]) @ b)[:, None] + 4 * w[None, d : d + 3]
        law[k] = expit(offset[:, :, None, None] + np.stack(np.indices((6, 6)), 2) @ b)
    return law


def fit(z, s, r, x, labels, buy, ours, armored):
    y = z["win"].astype("f")
    count = np.bincount(r)
    tier = z["buy_" + s].astype(float)
    actual = np.stack([np.bincount(r, labels[:, k]) for k in [0, 1]], 1).astype("f")
    out = {
        k: np.zeros(len(y)) for k in ("joint", "balance", "independent", "own", "pool", "equal", "credit", "earlier")
    }
    actor = np.zeros_like(labels)
    revised = np.zeros_like(labels)
    for key in (
        "surprise",
        "residual",
        "innovation",
        "raw",
        "reset",
        "stock_only",
        "separate",
        "armored",
        "reset_raw",
        "alone",
        "common",
        "old",
        "uniform",
    ):
        out[key] = np.zeros(len(y))
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        assert not np.intersect1d(z["r"][tr], z["r"][te]).size
        u, v = tr[r], te[r]
        idx = (te.cumsum() - 1)[r[v]]
        estimates = {}
        for key in ("credit", "full"):
            transform = scale(x[key], u)
            predict = models(transform(x[key][u]), buy[r[u]], labels[u])
            estimates[key] = predict(transform(x[key][v]))
            if key == "credit":
                credit_train = predict(transform(x[key][u]))
        pistol0 = z["ledger"][:, 17].astype(bool)
        estimates["common"] = adjust(
            credit_train, estimates["credit"], buy[r[u]], labels[u], pistol0[r[u]], pistol0[r[v]]
        )
        estimates["cal"] = adjust(
            predict(transform(x["full"][u])), estimates["full"], buy[r[u]], labels[u], pistol0[r[u]], pistol0[r[v]]
        )
        revised[v] = (estimates["cal"] * tier[r[v], :, None]).sum(1)
        estimates["earlier"] = predict(transform(x["earlier"][v]))
        start = count[te].cumsum() - count[te]
        estimates["old"] = adjust(
            predict(transform(x["full"][u])), estimates["earlier"], buy[r[u]], labels[u], pistol0[r[u]], pistol0[r[v]]
        )
        estimates["uniform"] = (np.add.reduceat(estimates["cal"], start, axis=0) / count[te, None, None])[idx]
        estimates["equal"] = (np.add.reduceat(estimates["full"], start, axis=0) / count[te, None, None])[idx]
        actor[v] = (estimates["full"] * tier[r[v], :, None]).sum(1)
        mass = {k: integrate(val, idx, count[te]) * tier[te, :, None, None] for k, val in estimates.items()}
        base = scale(z["ledger"], tr)(z["ledger"])
        laws = deviation(z, tr, te, buy, ours, actual, base, y, pistol0, armored)
        for key, val in laws.items():
            out[key][te] = (val * mass["cal"]).sum((1, 2, 3))
        for key in ("old", "uniform", "common"):
            out[key][te] = (laws["armored"] * mass[key]).sum((1, 2, 3))
        out["reset_raw"][te] = (laws["reset"] * mass["full"]).sum((1, 2, 3))
        out["raw"][te] = (laws["surprise"] * mass["full"]).sum((1, 2, 3))
        p = z["ledger"][:, 17, None]
        pistol = (z["counts"][:, :2] - 3) * p * 2
        for name in ("balance", "own", "independent", "joint", "pool"):
            design = base
            if name in ("own", "independent"):
                design = np.c_[base, 3 * ours]
            if name == "pool":
                design = np.c_[base, pistol].astype("f")
            n = design.shape[1]
            center = ours if name == "balance" else np.zeros_like(ours)
            use = float(name != "own")
            fitx = np.c_[design[tr], buy[tr] * 4, 3 * (actual[tr] - center[tr]) * use]
            w = logistic(fitx, y[tr])
            offset = (design[te] @ w[:n] - 3 * center[te] @ w[-2:])[:, None] + 4 * w[None, n : n + 3]
            table = expit(offset[:, :, None, None] + np.stack(np.indices((6, 6)), 2) @ (3 * w[-2:] * use))
            out[name][te] = (table * mass["full"]).sum((1, 2, 3))
            if name == "balance":
                for key in ("equal", "credit", "earlier"):
                    out[key][te] = (table * mass[key]).sum((1, 2, 3))
    with np.load(OUT / f"epidoteblend-{s}-local.npz") as a:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[k], a[k])
        np.testing.assert_allclose(out["joint"], a["joint"], atol=1.0e-5)
        no_delta = out["armored"].copy()
        delta = logit(a["shift"]) - logit(a["inferred"])
        out = {k: expit(logit(p) + delta) for k, p in out.items()}
        out["no_delta"] = no_delta
        out["half"] = (out["armored"] + out["separate"]) / 2
        out.update(tactical=a["tactical"], shift=a["shift"])
    return out, actor, revised


def main():
    z = load()
    d = development()[0]
    r, j, _, x = features(d, z)
    labels = outcomes(z, r, j)
    buy = target(z)
    armored, ours = friendly(z)
    frame = d.iloc[z["r"]].reset_index(drop=True)
    n = len(frame)
    start = first(z["r"] * 2 + z["side"], z["tick"], np.zeros(n), np.ones(n, bool))
    pistol = np.isin(frame["round"], [1, 13])
    np.testing.assert_array_equal(pistol, z["ledger"][:, 17])
    masks = dict(
        all=np.arange(n),
        first=start,
        later=np.setdiff1d(np.arange(n), start),
        pistol=np.flatnonzero(pistol),
        other=np.flatnonzero(~pistol),
    )
    rows = []
    for s in SPLITS:
        out, actor, revised = fit(z, s, r, x, labels, buy, ours, armored)
        for key, ix in masks.items():
            tests = [("tactical", "balance"), ("tactical", "pool"), ("shift", "joint")]
            tests.extend(
                [
                    ("tactical", model)
                    for model in (
                        "surprise",
                        "innovation",
                        "residual",
                        "independent",
                        "reset",
                        "separate",
                        "stock_only",
                        "armored",
                    )
                ]
            )
            tests.extend(
                [("raw", "surprise"), ("reset_raw", "reset"), ("separate", "armored"), ("independent", "separate")]
            )
            tests.extend([(q, "armored") for q in ("alone", "old", "uniform", "common", "no_delta")])
            tests.append(("tactical", "half"))
            if key in ("all", "pistol"):
                tests.extend(
                    [(k, "balance") for k in ("shift", "joint", "own", "independent", "equal", "credit", "earlier")]
                )
            evaluate(
                rows,
                s,
                "friendly",
                key,
                frame.iloc[ix].reset_index(drop=True),
                z["win"][ix].astype(float),
                {k: v[ix] for k, v in out.items()},
                tests,
                np.ones(len(ix)),
            )
            if s == "strict" and key in ("pistol", "other"):
                take = np.flatnonzero(np.isin(r, ix))
                for k, label in enumerate(("wounded", "stocked")):
                    evaluate(
                        rows,
                        s,
                        "friendly",
                        key,
                        frame.iloc[r[take]].reset_index(drop=True),
                        labels[take, k].astype(float),
                        dict(raw=actor[take, k], adjusted=revised[take, k]),
                        [("raw", "adjusted")],
                        1 / np.bincount(r)[r[take]],
                        task=label,
                    )
        print(
            s,
            [
                (k, float(round(((z["win"] - out[k]) ** 2).mean(), 8)))
                for k in ("tactical", "balance", "armored", "alone", "common")
            ],
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "feldsparvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

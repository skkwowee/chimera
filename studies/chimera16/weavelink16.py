"""Can one casualty forecast condition on the other at an injury clock?

Development only, strict exclusions of event, both teams and map.
Keep ripplejoint16's 10,981 observations, role ordering, inputs and
win surface. The original uses focal deaths (all causes) by tick +64
and the first off-duel firearm death by +192. Also align both horizons
at +192. The two clocks have different joint targets. Compare joint
scores within, never across horizons. The win target stays the same.

Fit a conditional off-duel hazard and side given the two binary focal
losses. At test time enumerate all four hypothetical states. No
realized outcome selects a prediction. Also reverse the factorization.
The fixed-margin variant rescales rows and columns to the original held
margins. Contrast with products of the new joint's own margins. These
distinguish changes in marginal quality from dependence. No assumptions
about which event actually precedes the other or causes a player action.
All margins in the wrong-role control stay fixed while the linkage
swaps victim-only and shooter-only death states. Incidence retains
the adjusted chance of an off-duel loss for each row and allocates
its side independently. Direction changes only the side split inside
each row, holding each row's incidence at the independent rate. Both
preserve forecast margins. Pooled merges the two single-loss states
before rescaling to erase which duelist died. The aligned outcome
combines a single focal loss and an off-duel loss by that same side.
It ignores all other casualties after the first off-duel death and
cross-group casualties other than the duelists themselves. Repeated
injury clocks can overlap, addressed by series and event resampling
with held forecasts fixed and a per-round sensitivity check. Positive
gains reduce expected summed Brier or natural log loss. For a stronger
challenge at +192, support also gives the focal pair estimator current
inbound and outbound contact, proximity and off-duel information. Its
fixed variant applies the same association under the new margins.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from exactbridge16 import partners
from history16 import OUT, development
from rippleaway16 import design, prepare
from ripplegrid16 import read
from ripplejoint16 import extra, fetch, marginal, recover
from ripplepath16 import designs, load, paired
from scipy.special import expit


def inputs(d):
    t = read()
    a = prepare(d)
    for k in ("r", "i", "j", "tick"):
        np.testing.assert_array_equal(a[k], t[k])
    original = fetch("strict", t)
    actual = a["after"][:, 0, 2] + 1
    np.testing.assert_array_equal(actual, original["other"])
    assert original["use"].all()
    forms, _ = design(a)
    kit, place = extra(t)
    basic = designs(t)
    central = np.c_[basic["direct"], 0.25 * kit, place, 0.25 * forms["local"][:, -6:]]
    plus = forms["full"][:, forms["local"].shape[1] :]
    direct = np.c_[central, 0.25 * plus]
    duel = np.c_[basic["raw"], kit]
    original["raw"] = load("strict", t)["joint"]
    # For each pair loss, allow either surviving side's reserves and
    # potential entries into the original duel to modulate the link.
    reserves = 1 / np.maximum(t["count"] - 1, 1)
    context = np.c_[reserves, forms["local"][:, -6:]]
    assert np.isfinite(context).all()
    return (
        t,
        original,
        dict(
            direct=direct,
            duel=duel,
            support=np.c_[duel, context[:, 2:], 0.25 * plus],
            raw=basic["raw"],
            outside=forms["full"],
            context=context,
        ),
    )


def offsets(x, target, code, train, test, levels, c, context=None):
    # Shape N x branch. Fit one shared baseline with branch-specific
    # intercept and optional interaction slopes. Test all alternatives.
    options = 2 * np.eye(levels)
    tr = options[code[train]]
    block = [x[train], tr]
    if context is not None:
        mult = tr[:, :, None] * context[train, None, :]
        block.append(mult.reshape(len(tr), -1))
    fit = fitlog(np.column_stack(block), target[train], c)
    coef = fit.coef_[0]
    width = x.shape[1]
    logits = (x[test] @ coef[:width] + fit.intercept_[0])[:, None] + (options @ coef[width : width + levels])[None]
    if context is not None:
        delta = coef[width + levels :].reshape(levels, -1)
        logits += 2 * (context[test] @ delta.T)
    return expit(logits)


def other_given_pair(x, other, code, possible, tr, te, context=None):
    scaled = (x - x[tr].mean(0)) / x[tr].std(0).clip(min=0.12)
    exist = offsets(scaled, other > 0, code, tr, te, 4, 0.018, context)
    side = offsets(scaled, other == 2, code, tr & (other > 0), te, 4, 0.018, context)
    exist[~possible[te]] = 0
    return np.stack([1 - exist, exist * (1 - side), exist * side], axis=2)


def pair_given_other(x, loss, other, tr, te):
    v, s = loss.T
    p = offsets(x, v, other, tr, te, 3, 0.08)
    q, r = [offsets(x, s, other, tr & (v == k), te, 3, 0.08) for k in (False, True)]
    return np.stack([(1 - p) * (1 - q), p * (1 - r), (1 - p) * q, p * r], axis=1)


def product(p, q):
    return p[:, :, None] * q[:, None, :]


def rebase(joint, p, q):
    # Iterative proportional fitting keeps both forecasts unchanged.
    # Off-duel impossible states have exactly zero column targets.
    z = joint.copy()
    for _ in range(60):
        z *= p[:, :, None] / z.sum(2, keepdims=True).clip(min=1e-200)
        z *= q[:, None, :] / z.sum(1, keepdims=True).clip(min=1e-200)
        if abs(z.sum(2) - p).max() < 1e-10:
            break
    np.testing.assert_allclose(z.sum(2), p, atol=1e-9)
    np.testing.assert_allclose(z.sum(1), q, atol=1e-9)
    return z


def train(d, t, base, x, ticks):
    n = len(t["r"])
    loss = t["pair"] <= ticks
    code = loss @ np.array([1, 2])
    other = base["other"]
    possible = (t["count"] >= 2).all(1)
    assert possible[other > 0].all()
    y = t["win"]
    p = base["pair"].copy()
    raw = base["raw"].copy()
    support = np.empty_like(p)
    q = base["away"].copy()
    grid = base["grid"].copy()
    cond = np.empty_like(grid)
    interact = np.empty_like(grid)
    backward = np.empty_like(grid)
    seen = np.zeros(n, bool)
    for k, (tr, te) in enumerate(partners(d, t["r"], 0, "both", True)):
        assert not seen[te].any()
        seen[te] = True
        if ticks == 192:
            p[te] = paired(x["duel"], loss, tr, te)
            raw[te] = paired(x["raw"], loss, tr, te)
            support[te] = paired(x["support"], loss, tr, te)
            grid[te] = recover(x["direct"], y, code, other, t["count"], tr, te)
        elif k % 40 == 0:
            np.testing.assert_allclose(p[te], paired(x["duel"], loss, tr, te), atol=1.0e-8)
            check = marginal(x["outside"], other, tr, te)
            check[~possible[te]] = [1, 0, 0]
            np.testing.assert_allclose(q[te], check, atol=1.0e-8)
            np.testing.assert_allclose(grid[te], recover(x["direct"], y, code, other, t["count"], tr, te), atol=1.0e-8)
        cond[te] = other_given_pair(x["outside"], other, code, possible, tr, te)
        interact[te] = other_given_pair(x["outside"], other, code, possible, tr, te, x["context"])
        backward[te] = pair_given_other(x["duel"], loss, other, tr, te)
        if k % 20 == 0:
            print(ticks, k, seen.sum(), flush=True)
    assert seen.all()
    predict = product(p, q)
    forward = p[:, :, None] * cond
    reverse = backward * q[:, None, :]
    rich = p[:, :, None] * interact
    pure = rebase(forward, p, q)
    backward_fixed = rebase(reverse, p, q)
    blend = (pure + backward_fixed) / 2
    wrong = rebase(p[:, :, None] * cond[:, [0, 2, 1, 3]], p, q)
    # Dismantle the conditional model without a fresh fit. The joint
    # still has the original pair and outside-fight probabilities.
    incidence = pure.copy()
    share = q[:, None, 1:] / q[:, None, 1:].sum(2, keepdims=True).clip(min=1.0e-100)
    incidence[:, :, 1:] = pure[:, :, 1:].sum(2, keepdims=True) * share
    direction = predict.copy()
    direction[:, :, 1:] = rebase(pure[:, :, 1:], predict[:, :, 1:].sum(2), q[:, 1:])
    pooled = cond.copy()
    pooled[:, 1:3] = cond[:, 1:3].mean(1, keepdims=True)
    pooled = rebase(p[:, :, None] * pooled, p, q)
    for z in (pooled, incidence, direction):
        np.testing.assert_allclose(z.sum(2), p, atol=1.0e-9)
        np.testing.assert_allclose(z.sum(1), q, atol=1.0e-9)
    forms = dict(
        incidence=incidence,
        direction=direction,
        pooled=pooled,
        independent=predict,
        raw=product(raw, q),
        conditional=forward,
        only_margins=product(p, forward.sum(1)),
        fixed=pure,
        reverse=reverse,
        reverse_fixed=backward_fixed,
        both=blend,
        interaction=rich,
        wrong=wrong,
        reverse_margins=product(reverse.sum(2), q),
        interaction_fixed=rebase(rich, p, q),
        raw_fixed=rebase(forward, raw, q),
    )
    if ticks == 192:
        forms["support"] = product(support, q)
        forms["support_fixed"] = rebase(forward, support, q)
    truth = np.eye(12)[3 * code + other].reshape(-1, 4, 3)
    if ticks == 64:
        np.testing.assert_allclose((predict * grid).sum((1, 2)), base["both"], atol=1.0e-10)
        np.testing.assert_allclose((forms["raw"] * grid).sum((1, 2)), base["basic"], atol=1.0e-10)
    for joint in forms.values():
        assert np.isfinite(joint).all() and joint.min() >= 0
        np.testing.assert_allclose(joint.sum((1, 2)), 1, atol=1.0e-10)

    np.savez_compressed(OUT / f"weavelink-{ticks}-local.npz", r=t["r"], tick=t["tick"], grid=grid, **forms)
    return truth, grid, forms


def outcome(joint):
    return dict(
        both_plus=joint[:, 3, 1:].sum(1),
        any_plus=joint[:, 1:, 1:].sum((1, 2)),
        aligned=joint[:, 1, 2] + joint[:, 2, 1],
        injured_two=joint[:, 1, 2],
        shooting_two=joint[:, 2, 1],
        split=joint[:, 1, 1] + joint[:, 2, 2],
    )


def evaluate(d, t, base, results):
    r = t["r"]
    assert len(r) == 10981
    order = np.lexsort((t["tick"], r))
    first = order[np.unique(r[order], return_index=True)[1]]
    rows = []

    def metric(h, task, key, reference, all_scores, expected=None, actual=None, scope="all"):
        delta = all_scores[reference] - all_scores[key]
        use = first if scope == "first" else np.arange(len(r))
        weight = 1 / np.bincount(r)[r[use]] if scope == "round" else np.ones(len(use))
        weight = weight / weight.sum()

        def mean(v):
            return weight @ v[use]

        row = dict(
            pair_ticks=h,
            scope=scope,
            task=task,
            model=key,
            reference=reference,
            n=len(use),
            rounds=len(first),
            base=mean(all_scores[reference]),
            score=mean(all_scores[key]),
            gain=mean(delta),
        )
        if expected is not None:
            row.update(
                observed=mean(actual),
                prior=mean(expected[reference]),
                predicted=mean(expected[key]),
                movement=mean(abs(expected[reference] - expected[key])),
            )
        row.update(compare(d.iloc[r[use]], delta[use], weight))
        rows.append(row)

    win = t["win"]
    for h, (truth, surface, forms) in results.items():
        brier = {k: ((p - truth) ** 2).sum((1, 2)) for k, p in forms.items()}
        logloss = {k: -np.log((p * truth).sum((1, 2)).clip(min=1e-12)) for k, p in forms.items()}
        probs = {k: (p * surface).sum((1, 2)) for k, p in forms.items()}
        probs.update(direct=base["direct"], original_raw=base["basic"], original=base["both"])
        loss = {k: (p - win) ** 2 for k, p in probs.items()}
        for k in forms:
            if k == "independent":
                continue
            ref = {"raw_fixed": "raw", "support_fixed": "support"}.get(k, "independent")
            metric(h, "joint", k, ref, brier)
            metric(h, "log", k, ref, logloss)
            metric(h, "win", k, ref, loss, probs, win)
        if h == 192:
            metric(h, "joint", "support_fixed", "reverse", brier)
            metric(h, "win", "support_fixed", "original_raw", loss, probs, win)
        for k, ref in [
            ("conditional", "only_margins"),
            ("reverse", "reverse_margins"),
            ("fixed", "wrong"),
            ("fixed", "incidence"),
            ("fixed", "direction"),
            ("fixed", "pooled"),
        ]:
            metric(h, "joint", k, ref, brier)
        for scope in ("round", "first"):
            for k in ("fixed", "conditional", "reverse"):
                metric(h, "joint", k, "independent", brier, scope=scope)
                metric(h, "win", k, "independent", loss, probs, win, scope)
        for k in ("independent", "conditional", "reverse"):
            metric(h, "win", k, "direct", loss, probs, win)
            if h == 192:
                for ref in ("original_raw", "original"):
                    metric(h, "win", k, ref, loss, probs, win)
        for task, y in outcome(truth).items():
            means = {k: outcome(p)[task] for k, p in forms.items()}
            err = {k: (v - y) ** 2 for k, v in means.items()}
            for k in ("fixed", "conditional", "reverse", "wrong", "incidence", "direction"):
                metric(h, task, k, "independent", err, means, y)
    return pd.DataFrame(rows)


def main():
    d = development()[0]
    t, base, x = inputs(d)
    tab = evaluate(d, t, base, {h: train(d, t, base, x, h) for h in (64, 192)})
    tab.to_csv(OUT / "weavelink.csv", index=False, float_format="%.10f")
    show = tab.query(
        "scope=='all' and pair_ticks==192 and reference=='independent' "
        "and model in ['fixed','support'] and task in ['joint','both_plus','win']"
    )
    print(
        show[
            [
                "task",
                "model",
                "base",
                "score",
                "gain",
                "series_low",
                "series_high",
                "event_low",
                "event_high",
                "observed",
                "prior",
                "predicted",
                "movement",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

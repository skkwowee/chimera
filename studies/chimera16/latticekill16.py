"""Resolve a predicted first personal exchange into two end states.

All regular preplant clocks from the development cohort. Match labels
come from prismmatch (mutual first opposing firearm damage by three
seconds). Keep all short rounds and no-match windows in prospective
scores. At five seconds from the original clock, each participant is
alive (0), died to this opponent (1) or died elsewhere (2). Use the
recorded killer for deaths of any cause. Each cell is indexed by
3 * T status + CT status. Both dying to one another is possible.

Fit a nine-way model on training matches, pooled over both sides. Direct
ignores the ordering, giving both perspectives equal weight. Ordered
puts the first damager first, then at prediction time averages BOTH
orders using prismbalance held direction probabilities. No actual
pair, identity, shot or future state selects a prediction. Compare the
same held pair marginals with direct, uniform-order, inverted-order and
wrong-cover baselines. Separately test independent pair probabilities.
The orderless and ordered models use identical pre-clock features.
The one-stage raw logistic uses every living directed pair and a
compact set of movement, sight, aim, weapon and support features.
The pooled control averages two legal distributions over partner
assignments. Smoothed averages the direct and ordered conditional
terminal probabilities. These two sensitivities were added after
checking initial map results.

Prospective score is a sum of Brier losses per clock over 25 unordered
pairs (terminal includes no match) or 50 directed credits (killer).
Scores conditional on matches are retrospective component checks.
Clean means the killer survives after killing the opposing partner.
Third includes a death not credited to the opposing partner. The alert
table measures the best directed pair per clock, including a comparison
on exactly the clocks when ordered reaches 30%. Early means at least
one second for the kill, within five seconds of the pause.

A follow-up checks an additional risk to the named killer. Cross
means the player kills that partner but dies to someone else by
five seconds. It is not necessarily a deliberate trade, and includes
teammate kills. Conditional scores on observed credited links are
diagnostic only. The prospective cross scores use all 50 links.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from prismbalance16 import path as balance
from prismmatch16 import truth
from reticleevent16 import data
from scipy.optimize import minimize
from scipy.special import softmax
from strandfit16 import SPLITS
from volleyfirst16 import folds

SWAP = np.arange(9).reshape(3, 3).T.ravel()
SELF = np.arange(9) // 3
OTHER = np.arange(9) % 3
BACK = J[:25] * 5 + I[:25]
np.testing.assert_array_equal(I[BACK], J[:25])


def targets():
    t = data()
    r = t["r"]
    with np.load(OUT / "outcomes-local.npz") as f:
        when, who = f["when"][r], f["who"][r]
    assert when.min() == 0 and when.max() == 320
    np.testing.assert_array_equal(when == 0, who < 0)
    y, _, tie = truth(t)
    a, b = sides(t["hurt"])
    i, j = I[:25], J[:25]

    def status(i, j):
        return np.where(when[:, i] == 0, 0, np.where(who[:, i] == j, 1, 2))

    end = 3 * status(i, j) + status(j, i)
    first = np.minimum(a, b)
    dead = np.where(when > 0, when, 321)
    assert (np.minimum(dead[:, i], dead[:, j])[y] >= first[y]).all()
    return dict(r=r, y=y, end=end, lead=first, dead=dead, who=who, order=a <= b, tie=tie | (y & (a == b)).any(1))


def predictors(r):
    with np.load(OUT / "coststate-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        b = f["base"]
        pair = f["pair"]
        gear = f["gear"]
        helpers = f["allies"]
        valid = f["valid"]
        # Both individual states and the local support around either end.
        v = np.concatenate(
            [
                b[:, :, [0, 1, 2, 9]],
                pair[:, :, [0, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18]],
                gear[:, :, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19]],
                helpers[:, :, [0, 3]],
                f["support"],
            ],
            axis=2,
        )
        wrong = f["wrong"]
        v[:, :, 1:3] *= 0.5
    return valid, v, wrong


def fit(x, y, w):
    # Ridge shrinkage on the constant too. Keep rare and absent cells.
    mu = np.average(x, axis=0, weights=w)
    z = np.ascontiguousarray(np.c_[np.ones(len(x)), x - mu], dtype=float)
    w = w[:, None]
    hot = np.eye(9)[y]

    def fun(theta):
        b = theta.reshape(-1, 9)
        log = z @ b
        log -= log.max(1, keepdims=True)
        p = np.exp(log)
        total = p.sum(1, keepdims=True)
        loss = np.sum(w * (np.log(total) - (log * hot).sum(1, keepdims=True)))
        g = z.T @ (w * (p / total - hot))
        return loss + 2 * (theta @ theta), g.ravel() + 4 * theta

    result = minimize(
        fun, np.zeros(z.shape[1] * 9), jac=True, method="L-BFGS-B", options={"maxiter": 140, "ftol": 1.0e-7}
    )
    assert result.success, result.message
    beta = result.x.reshape(-1, 9)
    return beta[1:], beta[0] - mu @ beta[1:]


def cache(split):
    return OUT / f"latticekill-{split}-local.npz"


def build(split):
    d = development()[0]
    t = targets()
    r = t["r"]
    valid, x, wrong = predictors(r)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    i, j = np.where(t["y"])
    assert valid[i, j].all()
    turn = t["order"][i, j]
    pair = t["end"][i, j]
    right = BACK[j]
    actor = np.where(turn, j, right)
    label = np.where(turn, pair, SWAP[pair])
    direct = np.r_[x[i, j], x[i, right]]
    direct_label = np.r_[pair, SWAP[pair]]
    sample = x[i, actor]
    wrong_sample = np.concatenate([sample[:, :-12], wrong[i, actor]], axis=1)
    n = use.sum()
    out = dict(
        direct=np.zeros((n, 25, 9), dtype="f"),
        ordered=np.zeros((n, 2, 25, 9), dtype="f"),
        wrong=np.zeros((n, 2, 25, 9), dtype="f"),
        prior=np.zeros((n, 9), dtype="f"),
    )
    seen = np.zeros(len(r), bool)
    index = np.cumsum(use) - 1
    for it, (a, b) in enumerate(groups):
        assert not (seen[b].any() or (a & b).any())
        seen[b] = True
        keep = a[i]
        sel = index[b]
        tr = np.tile(keep, 2)
        test = x[b]

        def both(train, lab, tr, v, weight):
            beta, offset = fit(train[tr].astype(float), lab[tr], np.full(tr.sum(), weight))
            h = softmax(v @ beta + offset, axis=2)
            return np.stack([h[:, :25], h[:, BACK][:, :, SWAP]], axis=1)

        out["direct"][sel] = both(direct, direct_label, tr, test, 0.5).mean(1)
        out["ordered"][sel] = both(sample, label, keep, test, 1.0)
        test[:, :, -12:] = wrong[b]
        out["wrong"][sel] = both(wrong_sample, label, keep, test, 1.0)
        avg = 1 + np.bincount(label[keep], minlength=9)
        out["prior"][sel] = avg / avg.sum()
        if it % 20 == 0:
            print(split, it, flush=True)
    np.testing.assert_array_equal(seen, use)
    for value in out.values():
        np.testing.assert_allclose(value.sum(-1), 1, atol=2.0e-6)
    np.savez(cache(split), r=r[use], **out)


def rawpath(split):
    return OUT / f"latticekill-{split}-raw-local.npz"


def raw(split):
    # Direct single logistic, all live directed pairs and clocks.
    # Predicts the joint event of match by +3 and credit by +5.
    from commitjoint16 import fitlog

    t = targets()
    r = t["r"]
    d = development()[0]
    valid, x, _ = predictors(r)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    select = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        17,
        18,
        20,
        21,
        22,
        23,
        30,
        31,
        32,
        33,
        40,
        41,
        46,
        47,
    ]
    row, col = np.where(valid)
    z = x[row, col]
    del x
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        s = f["state"][row, col]
    near, aim, other = z[:, 4], z[:, 5], z[:, 6]
    mat = np.c_[
        z[:, select], s[:, 13], s[:, 15], near * aim, near * other, z[:, 7] * aim * z[:, 23], z[:, 8] * other * z[:, 33]
    ].astype(float)
    pair = np.where(col < 25, col, 5 * (col % 5) + col // 5 - 5)
    cell = t["end"][row, pair]
    label = t["y"][row, pair] & np.where(col < 25, cell % 3 == 1, cell // 3 == 1)
    seen = np.zeros(len(r), bool)
    p = np.zeros(valid.shape)
    for it, (a, b) in enumerate(groups):
        assert not (seen[b].any() or (a & b).any())
        seen[b] = True
        tr = a[row]
        te = b[row]
        model = fitlog(mat[tr], label[tr], 0.1)
        p[row[te], col[te]] = model.predict_proba(mat[te])[:, 1]
        if it % 20 == 0:
            print("raw", split, it, flush=True)
    np.testing.assert_array_equal(seen, use)
    np.savez(rawpath(split), r=r[use], p=np.stack(sides(p[use]), axis=-1))


def incidence(y, cell):
    return y[:, :, None] * np.stack([OTHER[cell] == 1, SELF[cell] == 1], axis=2)


def bulletin(kill, targets, t, frame, split, name, gate):
    # One spectator camera per five-second clock. Do not suppress later
    # calls based on prior errors or outcomes.
    n = len(frame)
    ix = np.arange(n)
    key = kill.reshape(n, 50).argmax(1)
    j, side = key // 2, key % 2
    target = np.where(side == 0, J[j], I[j])
    actor = np.where(side == 0, I[j], J[j])
    p = kill[ix, j, side]
    y = targets[ix, j, side]
    tick = t["dead"][ix, target]
    ally = t["dead"][ix, actor] <= 320
    hit = t["y"][ix, j]
    rows = []
    for scope, threshold in [("all", c) for c in (0, 0.1, 0.2, 0.3, 0.4, 0.5)] + [("ordered_clocks", 0.3)]:
        m = (p if scope == "all" else gate) >= threshold
        if not m.any():
            continue
        gain = y[m]
        same = hit[m]
        exact = m & y
        rows.append(
            dict(
                kind="alert",
                split=split,
                model=name,
                task="killer",
                threshold=threshold,
                n=m.sum(),
                scope=scope,
                calls=m.mean(),
                correct=gain.sum(),
                rate=gain.mean(),
                confidence=p[m].mean(),
                false_no_match=(~same).sum(),
                false_matched=(same & ~gain).sum(),
                early=(exact & (tick >= 64)).sum(),
                late=(exact & (tick < 64)).sum(),
                median=np.median(tick[exact]) / 64 if exact.any() else np.nan,
                died_also=(exact & ally).sum(),
                rounds=frame.loc[m, ["series", "demo", "round"]].drop_duplicates().shape[0],
            )
        )
    return rows


def parts(q):
    return np.stack([q[:, :, [1, 4, 7]].sum(2), q[:, :, [3, 4, 5]].sum(2)], axis=2)


def evaluate(split, d, labels):
    rows = []
    with np.load(cache(split)) as f:
        r = f["r"]
        reverse_order = f["ordered"].astype(float)
        direct = f["direct"].astype(float)
        wrong = f["wrong"].astype(float)
        pri = f["prior"].astype(float)[:, None, :]
    with np.load(balance(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        prob = f["prob"]
        who = f["who"][:, :, None]
    with np.load(OUT / f"prismmatch-{split}-scores-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(f["joint_prob"], prob, atol=1.0e-8)
        indep = f["independent_prob"]
        projected = f["projected_prob"]
        y = f["y"]
        valid = f["valid"]
    with np.load(rawpath(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        raw = f["p"]
    f = d.iloc[r].reset_index(drop=True)
    pick = np.searchsorted(labels["r"], r)
    t = {k: v[pick] for k, v in labels.items()}
    np.testing.assert_array_equal(t["r"], r)
    np.testing.assert_array_equal(t["y"], y)
    assert np.isfinite(who).all()
    cell = t["end"]
    n = len(f)
    truth_kill = incidence(y, cell)
    h, c = np.where(y)

    def integrate(mix, p=who):
        return p * mix[:, 0] + (1 - p) * mix[:, 1]

    ordered = integrate(reverse_order)
    scores = {}
    inc = {}
    cond = {}
    # For diagnostic scores only, each actual credited direction counts
    # once. A player killed by someone outside the pair has status 2.
    ka, kb, ks = np.where(truth_kill)
    actor = np.where(ks == 0, I[kb], J[kb])
    victim = np.where(ks == 0, J[kb], I[kb])
    cross_true = y[:, :, None] * (cell[:, :, None] == np.array([7, 5]))
    cross_label = cross_true[ka, kb, ks]
    response = t["dead"][ka, actor] - t["dead"][ka, victim]
    teammate = t["who"][ka, actor] // 5 == actor // 5
    stopped = cross_label.astype(bool)
    rows.append(
        dict(
            kind="outcome",
            scope="credited",
            split=split,
            model="observed",
            task="cross",
            n=len(ka),
            correct=stopped.sum(),
            rate=stopped.mean(),
            simultaneous=(stopped & (response == 0)).sum(),
            prior=(stopped & (response < 0)).sum(),
            teammate=(stopped & teammate).sum(),
            within_second=(stopped & (response > 0) & (response <= 64)).sum(),
            median=np.median(response[stopped]) / 64,
        )
    )
    credited = {}
    observed = np.eye(9)[cell[h, c]]
    yy = parts(observed[:, None, :])[:, 0]

    def diagnose(name, weight, q):
        np.testing.assert_allclose(q.sum(2), 1, atol=1.0e-6)
        assert (q >= 0).all() and (weight >= 0).all() and (weight <= 1).all()
        p = weight[:, :, None] * q
        risk = parts(p)
        assert (risk[~valid] == 0).all()
        inc[name] = risk

        def edge(v):
            return ((v - truth_kill) ** 2).sum((1, 2))

        yhat = np.where(y, np.take_along_axis(p, cell[:, :, None], axis=2)[:, :, 0], 1 - weight)
        state = (p * p).sum(2) + (1 - weight) ** 2 - 2 * yhat + 1
        duel = ((p[:, :, [1, 3]] - y[:, :, None] * (cell[:, :, None] == np.array([1, 3]))) ** 2).sum((1, 2))

        def collapsed(cells):
            return ((p[:, :, cells].sum(2) - y * np.isin(cell, cells)) ** 2).sum(1)

        scores[name] = dict(
            killer=edge(risk),
            terminal=state.sum(1),
            clean=duel,
            third=collapsed([2, 5, 6, 7, 8]),
            both=collapsed([4, 5, 7, 8]),
            opposed=collapsed([1, 3, 4, 5, 7]),
        )
        scores[name]["cross"] = ((p[:, :, [7, 5]] - cross_true) ** 2).sum((1, 2))
        v = q[h, c]
        conditional = q[ka, kb, np.where(ks == 0, 7, 5)] / parts(q[ka, kb][:, None, :])[np.arange(len(ka)), 0, ks]
        assert (conditional <= 1).all()
        credited[name] = dict(cross=(conditional - cross_label) ** 2)
        pred = parts(v[:, None, :])[:, 0]
        cond[name] = dict(
            killer=((pred - yy) ** 2).sum(1),
            terminal=((v - observed) ** 2).sum(1),
            nll=-np.log((v * observed).sum(1).clip(min=1.0e-20)),
            third=((v[:, [2, 5, 6, 7, 8]] - observed[:, [2, 5, 6, 7, 8]]).sum(1)) ** 2,
        )

    diagnose("ordered", prob, ordered)
    diagnose("independent", indep, ordered)
    diagnose("projection", projected, ordered)
    diagnose("direct", prob, direct)
    diagnose("pooled", 0.5 * (prob + projected), ordered)
    diagnose("smoothed", prob, 0.5 * (direct + ordered))
    diagnose("prior", prob, who * pri + (1 - who) * pri[:, :, SWAP])
    diagnose("even", prob, integrate(reverse_order, 0.5))
    diagnose("reverse", prob, integrate(reverse_order, 1 - who))
    diagnose("wrong", prob, integrate(wrong))
    inc["raw"] = raw
    inc["blend"] = (raw + inc["ordered"]) * 0.5
    for name in ("raw", "blend"):
        scores[name] = dict(killer=((inc[name] - truth_kill) ** 2).sum((1, 2)))
    gate = inc["ordered"].max((1, 2))
    for name in ["ordered", "raw", "direct", "independent", "reverse", "blend", "pooled", "smoothed"]:
        rows += bulletin(inc[name], truth_kill, t, f, split, name, gate)

    def add(kind, scope, frame, loss, mask, ref, model, task):
        a = loss[ref][task][mask]
        b = loss[model][task][mask]
        fr = frame.iloc[np.flatnonzero(mask)]
        w = np.full(len(fr), 1 / len(fr))
        rows.append(
            dict(
                kind=kind,
                scope=scope,
                split=split,
                ref=ref,
                model=model,
                task=task,
                n=len(fr),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **compare(fr, a - b, w),
            )
        )

    for name in scores:
        if name == "ordered":
            continue
        for task in scores[name]:
            add("score", "all", f, scores, np.ones(n, bool), name, "ordered", task)
            if name in ("raw", "direct", "independent", "even", "reverse", "wrong") and task in ("killer", "terminal"):
                add("score", "unique", f, scores, ~t["tie"], name, "ordered", task)
        if name in ("raw", "blend", "independent", "projection", "pooled"):
            continue
        add("credited", "all", f.iloc[ka], credited, np.ones(len(ka), bool), name, "ordered", "cross")
        for task in cond[name]:
            add("matched", "all", f.iloc[h], cond, np.ones(len(h), bool), name, "ordered", task)
    add("score", "all", f, scores, np.ones(n, bool), "raw", "blend", "killer")
    for ref, model in (("direct", "smoothed"), ("projection", "pooled"), ("raw", "direct")):
        for task in scores[ref]:
            add("score", "all", f, scores, np.ones(n, bool), ref, model, task)
    # Empirical outcomes only. First-hit perspective, held labels.
    oriented = np.where(t["order"][h, c], cell[h, c], SWAP[cell[h, c]])
    for j in range(9):
        rows.append(
            dict(
                kind="outcome",
                scope="all",
                split=split,
                model="observed",
                task=f"status_{j // 3}_{j % 3}",
                n=len(oriented),
                correct=(oriented == j).sum(),
                rate=(oriented == j).mean(),
            )
        )
    return rows


def score():
    d = development()[0]
    t = targets()
    rows = []
    for split in SPLITS:
        rows += evaluate(split, d, t)
    tab = pd.DataFrame(rows)
    front = [
        "kind",
        "split",
        "scope",
        "ref",
        "model",
        "task",
        "n",
        "base",
        "score",
        "gain",
        "series_low",
        "series_high",
    ]
    tab = tab[front + [k for k in tab if k not in front]]
    tab.to_csv(OUT / "latticekill.csv", index=False, float_format="%.11f")
    print(
        tab.query("split=='strict' and kind=='score' and scope=='all' and task=='killer'")[front]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    if args.split:
        if not args.raw:
            build(args.split)
        if not args.conditional:
            raw(args.split)
    else:
        if not args.score:
            for split in SPLITS:
                build(split)
                raw(split)
        score()

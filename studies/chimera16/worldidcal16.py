"""Nested calibration for named trade calls on development only."""

import numpy as np
import pandas as pd
from worldpreaim16 import fit as logistic
from worldutilityid16 import OUT, fit, run


def nested(x, u, i, y, ids, tr, te):
    # Predictions outside the outer training set are computed only with the outer fit.
    # Only the designated held rows are scored.
    folds = ids % 3
    masks = [(tr, ~tr)] + [(tr & (folds != j), tr & (folds == j)) for j in range(3)]
    assert np.all(np.sum([b for _, b in masks], axis=0) == 1)
    for a, b in masks:
        assert a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size
    p = fit(x, u, i, y, masks)
    event = 1 - p[:, 10]
    top = p[:, :10].argmax(1)
    conf = p[:, :10].max(1)
    identity = conf / event

    def cal(q, target, train):
        z = q.clip(1e-7, 1 - 1e-7)
        return logistic(np.c_[np.ones(len(q)), np.log(z), -np.log1p(-z)], target, None, ids, masks=[(train, te)])[te]

    choice = np.bincount(u, minlength=len(y)) > 1
    ec = cal(event, y < 10, tr)
    ic = cal(identity, top == y, tr & (y < 10) & choice)
    ic[~choice[te]] = 1
    return top[te], np.c_[
        event[te], identity[te], conf[te], ec, ic, ec * identity[te], event[te] * ic, ec * ic, cal(conf, top == y, tr)
    ]


def study(d, x, u, i, delay, actor, enemy, ids, sample, order, split, masks, *, rows):
    n = len(d)
    keys = d.kill_row.to_numpy()
    choices = enemy.sum(1) > 1
    for sec, lower in [(1, 1), (5, 1), (5, 32)]:
        y = np.where((delay >= lower) & (delay <= 64 * sec), actor, 10)
        top = np.full(n, -1)
        pred = np.full((n, 9), np.nan)
        for tr, te in masks:
            assert (top[te] == -1).all()
            top[te], pred[te] = nested(x, u, i, y, ids, tr, te)
        assert np.isfinite(pred).all() and enemy[np.arange(n), top].all()
        event, identity, conf, ec, ic, only_e, only_i, both, direct = pred.T
        correct = top == y
        for model, p, ref in [
            ("raw", conf, conf),
            ("event", only_e, conf),
            ("identity", only_i, conf),
            ("both", both, conf),
            ("direct", direct, conf),
            ("trade", ec, event),
            ("conditional", ic, identity),
        ]:
            target = (y < 10) if model == "trade" else correct
            use = ((y < 10) & choices) if model == "conditional" else np.ones(n, bool)
            loss = (p - target) ** 2
            diff = loss - (ref - target) ** 2
            sums = np.bincount(ids, weights=diff * use)
            count = np.bincount(ids, weights=use)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            threshold = 0.25 if lower == 32 else 0.5
            for policy in ["all"] if model in ("trade", "conditional") else ["all", "first", "fixed", "replay"]:
                if policy == "all":
                    sel = np.flatnonzero(use)
                elif policy == "replay":
                    # Retrospective top 150 distinct rounds. Cannot be used online.
                    rank = np.argsort(-p, kind="stable")
                    sel = rank[np.sort(np.unique(keys[rank], return_index=True)[1])[:150]]
                else:
                    candidates = order[(p if policy == "first" else conf)[order] >= threshold]
                    sel = candidates[np.unique(keys[candidates], return_index=True)[1]]
                if policy != "all":
                    assert len(np.unique(keys[sel])) == len(sel)
                assert len(sel) > 0
                hits = sel[target[sel]]
                rows.append(
                    dict(
                        split=split,
                        seconds=sec,
                        min_tick=lower,
                        threshold=threshold,
                        model=model,
                        policy=policy,
                        n=len(sel),
                        rounds=len(np.unique(keys[use])),
                        positive_rounds=len(np.unique(keys[use & (y < 10)])),
                        hits=len(hits),
                        false_calls=len(sel) - len(hits),
                        expected=p[sel].sum(),
                        raw_expected=ref[sel].sum(),
                        half_second=(delay[hits] >= 32).sum(),
                        one_second=(delay[hits] >= 64).sum(),
                        median_lead=np.median(delay[hits]) / 64 if len(hits) else -1,
                        brier=loss[sel].mean(),
                        reference_brier=np.mean((ref[sel] - target[sel]) ** 2),
                        all_delta=diff[use].mean(),
                        all_low=lo,
                        all_high=hi,
                    )
                )
        print(split, sec, flush=True)


if __name__ == "__main__":
    from functools import partial

    rows = []
    run(extension=partial(study, rows=rows))
    pd.DataFrame(rows).to_csv(OUT / "worldidcal16_scores.csv", index=False, float_format="%.10f")

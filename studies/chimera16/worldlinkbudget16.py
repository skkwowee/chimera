"""First-call calibration after nested selection. Development spectator only."""

import numpy as np
import pandas as pd
from worldlinkorder16 import OUT, fit, joint, run


def first(mask, score, cut, rounds, tick):
    ix = np.flatnonzero(mask & (score >= cut))
    order = ix[np.lexsort((tick[ix], rounds[ix]))]
    return order[np.unique(rounds[order], return_index=True)[1]]


def select(mask, score, hit, rounds, tick, budgets):
    # Sweep descending scores. Earlier calls replace later calls even on a miss.
    ix = np.flatnonzero(mask)
    ix = ix[np.argsort(-score[ix], kind="stable")]
    active = np.full(rounds.max() + 1, -1)
    nround = len(np.unique(rounds[ix]))
    best = {b: (0, 0, np.inf) for b in budgets}
    good = bad = 0
    for pos, j in enumerate(ix):
        key = rounds[j]
        old = active[key]
        if old < 0 or tick[j] < tick[old]:
            if old >= 0:
                good -= int(hit[old])
                bad -= int(not hit[old])
            good += int(hit[j])
            bad += int(not hit[j])
            active[key] = j
        if pos + 1 < len(ix) and score[ix[pos + 1]] == score[j]:
            continue
        for b in budgets:
            if bad <= int(nround * b / 100):
                best[b] = max(best[b], (good, -bad, score[j]))
    for b, (good, neg, cut) in best.items():
        use = first(mask, score, cut, rounds, tick)
        assert hit[use].sum() == good and len(use) == good - neg
        yield b, cut, use


def summarize(split, model, budget, frame, ids, sample, rounds, positive, output):
    g = pd.concat(frame, ignore_index=True)
    ix = g.row.to_numpy()
    assert len(np.unique(rounds[ix])) == len(ix)
    truth = g.hit.to_numpy()
    total = np.bincount(ids, weights=1 / np.bincount(rounds)[rounds])
    bad = np.bincount(ids[ix], weights=1 - truth, minlength=len(total))
    n = np.bincount(ids[ix], minlength=len(total))
    lo, hi = np.quantile(100 * bad[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
    for name in ["raw", "global_fit", "first_fit", "constant"]:
        p = g[name].to_numpy()
        loss = (p - truth) ** 2
        delta = loss - (g.raw.to_numpy() - truth) ** 2
        sums = np.bincount(ids[ix], weights=delta, minlength=len(total))
        low, high = np.quantile(sums[sample].sum(1) / n[sample].sum(1), [0.025, 0.975])
        output.append(
            dict(
                split=split,
                model=model,
                budget=budget,
                calibration=name,
                rounds=len(np.unique(rounds)),
                positive_rounds=positive,
                calls=len(ix),
                correct=truth.sum(),
                false=len(ix) - truth.sum(),
                false_per100=100 * bad.sum() / total.sum(),
                false_low=lo,
                false_high=hi,
                precision=truth.mean(),
                coverage=truth.sum() / positive,
                expected=p.sum(),
                median_s=g.loc[g.hit, "lead"].median(),
                brier=loss.mean(),
                delta=delta.mean(),
                low=low,
                high=high,
            )
        )


def study(d, k, past, now, enemy, r, s, z, y, lag, clear):
    target = np.where((y < 20) & (lag < 32), 20, y)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    tick = d.trigger_tick.to_numpy()
    positive = len(np.unique(rounds[target < 20]))
    names = d.pair.str.split("|", regex=False)
    sel = s < 20
    u, i = r[sel], s[sel]
    observed = y[u] == i
    budgets = [3.5, 5, 10]
    output = []
    paired = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        results = {(model, b): [] for model in ["stage", "direct"] for b in budgets}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in masks)
            full = joint(z, r, s, y, masks, slots=21)[:, :20]
            direct = joint(z, r, s, target, masks, slots=21)[:, :20]
            cond = fit(z[sel], lag[u] >= 32, None, ids[u], masks=[(a[u] & observed, b[u]) for a, b in masks])
            stage = np.zeros_like(full)
            stage[u, i] = full[u, i] * cond
            for model, p in dict(stage=stage, direct=direct).items():
                score = p.max(1)
                hit = p.argmax(1) == target
                assert (score > 0).all() and (score < 1).all()
                x = np.c_[np.ones(len(y)), np.log(score / (1 - score))]
                allfit = fit(x, hit, None, ids, masks=[(tr, te)])
                for b, cut, chosen in select(tr, score, hit, rounds, tick, budgets):
                    use = first(te, score, cut, rounds, tick)
                    assert tr[chosen].all() and te[use].all()
                    subset = np.zeros(len(y), bool)
                    subset[chosen] = True
                    assert len(chosen) > 0
                    selective = fit(x, hit, None, ids, masks=[(subset, te)])
                    frame = pd.DataFrame(
                        dict(
                            row=use,
                            hit=hit[use],
                            lead=lag[use] / 64,
                            raw=score[use],
                            global_fit=allfit[use],
                            first_fit=selective[use],
                            constant=(1 + hit[chosen].sum()) / (2 + len(chosen)),
                        )
                    )
                    results[model, b].append(frame)
        for (model, b), frames in results.items():
            summarize(split, model, b, frames, ids, sample, rounds, positive, output)
        total = np.bincount(ids, weights=1 / np.bincount(rounds)[rounds])
        for b in budgets:
            diff = np.zeros((2, len(total)))
            for model, sign in [("stage", 1), ("direct", -1)]:
                g = pd.concat(results[model, b], ignore_index=True)
                for j, mask in enumerate([g.hit, ~g.hit]):
                    diff[j] += sign * np.bincount(ids[g.row.to_numpy()[mask.to_numpy()]], minlength=len(total))
            for name, v in zip(["correct", "false"], diff, strict=True):
                low, high = np.quantile(100 * v[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                paired.append(
                    dict(
                        split=split,
                        budget=b,
                        metric=name,
                        delta_count=int(v.sum()),
                        per100=100 * v.sum() / total.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(paired).to_csv(OUT / "worldlinkbudget16_paired.csv", index=False, float_format="%.10f")
    pd.DataFrame(output).to_csv(OUT / "worldlinkbudget16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)

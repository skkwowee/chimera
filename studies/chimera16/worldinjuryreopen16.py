"""Forecast maintained cover or reopened lines from the initial injury. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjuryescape16 import OUT, blocked, data, evaluate, fit


def follow(d, z, ix, x, a, b, t, stop, pose, escape, cover, log):
    n = len(t)
    e = np.flatnonzero(escape)
    assert (cover[e] <= 32).all()
    times = np.arange(8, 65, 8)
    victim = np.stack([pose(at)[e, b[e]] for at in times], 1)
    shooter = np.stack([pose(at)[e, a[e]] for at in times], 1)
    sub = d.iloc[e].reset_index(drop=True)
    fixed = blocked(sub, x[e, a[e]], victim)
    moving = blocked(
        sub.iloc[np.repeat(np.arange(len(e)), len(times))].reset_index(drop=True),
        shooter.reshape(-1, shooter.shape[-1]),
        victim.reshape(-1, 1, victim.shape[-1]),
    ).reshape(len(e), -1)
    death = np.full(n, 999)
    for q in e:
        key = z["r"][ix[q]]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, _, v, _, kind, _ = log[lo:hi].T
        dt = stamp - t[q]
        hit = (kind == 1) & ((v == a[q]) | (v == b[q])) & (dt > 0) & (dt <= 64)
        if hit.any():
            death[q] = dt[hit].min()
    # 0 no cover, 1 sustained, 2 original only opens, 3 moving only opens,
    # 4 both open, 5 participant death, 6 plant/end, 7 missing.
    code = np.zeros(n, int)
    event = np.zeros(n, int)
    for j, q in enumerate(e):
        at = cover[q] // 8 - 1
        assert (fixed[j, at - 1 : at + 1] & moving[j, at - 1 : at + 1]).all()
        code[q] = 1
        event[q] = 64
        for h in range(at + 1, len(times)):
            if min(death[q], stop[q]) <= times[h]:
                code[q] = 5 if death[q] <= stop[q] else 6
            elif min(victim[j, h, 5], shooter[j, h, 5]) <= 0:
                code[q] = 7
            elif not fixed[j, h] or not moving[j, h]:
                code[q] = 4 if not (fixed[j, h] or moving[j, h]) else (2 if not fixed[j, h] else 3)
            if code[q] != 1:
                event[q] = times[h]
                break
    assert np.all(event[e] > cover[e])
    print("outcomes", np.bincount(code, minlength=8), flush=True)
    return code, event


def test(d, z, ix, x, a, b, t, stop, pose, bank, escape, cover, log):
    assert escape.sum() == 312
    code, event = follow(d, z, ix, x, a, b, t, stop, pose, escape, cover, log)
    tasks = dict(sustain=code == 1, reopen=np.isin(code, [2, 4]), actual=np.isin(code, [3, 4]))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        p = fit(bank["motion"], escape, None, ids, masks=masks, sample_weight=wt)
        for task, label in dict(cover=escape, **tasks).items():
            preds = {
                name: fit(bank[name], label, None, ids, masks=masks, sample_weight=wt)
                for name in ("motion", "corner", "reverse", "peer")
            }
            pairs = [("motion", name) for name in ("corner", "reverse", "peer")]
            if task != "cover":
                scale = np.zeros(len(d))
                for tr, te in masks:
                    scale[te] = np.average(label[tr & escape], weights=wt[tr & escape])
                preds["rate"] = p * scale
                preds["stage"] = p * fit(
                    bank["motion"], label, None, ids, masks=[(tr & escape, te) for tr, te in masks], sample_weight=wt
                )
                pairs.extend([("stage", "rate"), ("motion", "rate"), ("stage", "motion")])
            for model, ref in pairs:
                loss = (preds[model] - label) ** 2
                other = (preds[ref] - label) ** 2
                diff = loss - other
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(d),
                        rounds=rounds.max() + 1,
                        positive=label.sum(),
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
            for name, score in preds.items():
                for cut in [0.05, 0.1, 0.2, 0.4]:
                    ix0 = np.flatnonzero(score >= cut)
                    order = ix0[np.lexsort((-score[ix0], t[ix0], rounds[ix0]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[label[take]]
                    entry = cover[good] - 8
                    calls.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            cut=cut,
                            positive_rounds=len(np.unique(rounds[label])),
                            calls=len(take),
                            correct=len(good),
                            false=len(take) - len(good),
                            expected=score[take].sum(),
                            entry_s=np.median(entry) / 64 if len(good) else None,
                            entry_quarter=(entry >= 16).sum(),
                            reopen_half=(event[good] >= 32).sum() if task in ("actual", "reopen") else None,
                        )
                    )
        print(split, flush=True)
    for tag, values in dict(scores=output, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjuryreopen16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=test))

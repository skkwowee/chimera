"""Fixed one- and two-second first casualties, then second deaths. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinksync16 import ITEMS, OUT, evaluate, fit, run, study


def outcomes(d, k, dead, *, detail=False):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    end = np.zeros(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ITEMS / f"{series}_{demo}.npz") as f:
            stop = dict(zip(f["r"], f["t"] + f["remaining"], strict=True))
            end[ix] = [stop[key] for key in d.trigger_row.iloc[ix]]
    assert (end > d.trigger_tick).all()
    first = np.full(len(k), 3)
    second = first.copy()
    lag = np.full(len(k), 999)
    actors = np.full((len(d), 2), -1)
    targets = actors.copy()
    ties = np.zeros((len(d), 2), bool)
    for q, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, src, v, _, kind, _ = log[lo:hi].T
        hit = (stamp > t) & (stamp <= min(t + 128, end[q])) & (kind == 1)
        for j, time in enumerate(np.unique(stamp[hit])[:2]):
            victims = np.unique(v[hit & (stamp == time)])
            if j == 0:
                lag[q] = time - t
            if len(victims) != 1:
                ties[q, j] = True
                break
            a = victims.item()
            shooters = np.unique(src[hit & (stamp == time)])
            if len(shooters) == 1:
                actors[q, j] = shooters.item()
            targets[q, j] = a
            assert 0 <= a < 10
            role = 0 if a == k[q] else (1 if a // 5 == k[q] // 5 else 2)
            if j == 0:
                first[q] = role
            else:
                second[q] = role
    early = np.where(lag <= 64, first, 3)
    assert (early[dead < 3] == dead[dead < 3]).all()
    print(
        "stopped,one,two,second,ties",
        *[np.bincount(x, minlength=4) for x in [dead, early, first, second]],
        ties.sum(0),
        flush=True,
    )
    if detail:
        return first, second, ties, actors, targets
    return dict(stopped=dead, one=early, two=first, second=second)


def test(d, k, eligible, dead, controls, general, both):
    d = d.loc[eligible].reset_index(drop=True)
    k = k[eligible]
    x = both[eligible]
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    roles = outcomes(d, k, dead[eligible])
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []

    def compare(split, task, label, pred, pairs):
        for model, ref in pairs:
            loss = (pred[model] - label) ** 2
            other = (pred[ref] - label) ** 2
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
        pred = dict(direct=fit(x, win, None, ids, masks=masks, sample_weight=wt))
        events = {}
        for horizon, role in roles.items():
            for j, name in enumerate(["killer", "ally", "opponent"]):
                label = role == j
                key = horizon + "_" + name
                events[key] = np.full(len(d), np.nan)
        for tr, te in masks:
            nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in nested)
            aux = {}
            for horizon, role in roles.items():
                a = np.column_stack([fit(x, role == j, None, ids, masks=nested, sample_weight=wt) for j in range(3)])
                for j, name in enumerate(["killer", "ally", "opponent"]):
                    events[horizon + "_" + name][te] = a[te, j]
                aux[horizon] = a
            aux["pooled"] = np.c_[aux["one"][:, :2].sum(1), aux["one"][:, 2]]
            aux["any"] = aux["one"].sum(1)
            aux["timing"] = np.c_[aux["one"], aux["two"]]
            aux["chain"] = np.c_[aux["timing"], aux["second"]]
            for name, v in aux.items():
                pred.setdefault(name, np.full(len(d), np.nan))[te] = fit(
                    np.c_[x, v], win, None, ids, masks=[(tr, te)], sample_weight=wt
                )[te]
        for horizon, role in roles.items():
            for j, name in enumerate(["killer", "ally", "opponent"]):
                key = horizon + "_" + name
                label = role == j
                p = dict(
                    both=events[key],
                    controls=fit(controls[eligible], label, None, ids, masks=masks, sample_weight=wt),
                    general=fit(general[eligible], label, None, ids, masks=masks, sample_weight=wt),
                )
                compare(split, key, label, p, [("both", "controls"), ("both", "general")])
        pairs = [(h, "direct") for h in pred if h != "direct"] + [
            ("one", "stopped"),
            ("one", "pooled"),
            ("pooled", "any"),
            ("two", "one"),
            ("timing", "two"),
            ("chain", "timing"),
        ]
        compare(split, "winner", win, pred, pairs)
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinkfixed16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=partial(study, extension=partial(evaluate, extension=test)))

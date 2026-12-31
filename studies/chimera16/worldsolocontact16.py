"""First gun damage, last survivor death and winner from preplant clocks. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldpreaim16 import fit
from worldsoloclock16 import OUT, joint, main


def study(z, meta, keep, d, design, live, rounds, first, log, sight, f, projected):
    counts = live.reshape(-1, 2, 5).sum(2)
    row, side = np.where(counts == 1)
    slot = (live[row] & (np.arange(10) // 5 == side[:, None])).argmax(1)
    n = len(row)
    r = np.arange(n)
    pick = row + len(d) * side
    base = design["motion"][pick]
    enemy = live[row] & (np.arange(10) // 5 != side[:, None])

    def angles(face):
        incoming = face[row, :, slot] * enemy
        out = face[row, slot] * enemy
        visible = sight[row, :, slot] * enemy
        soon = projected[row, 1, :, slot] * enemy

        def second(v):
            return np.sort(v, axis=1)[:, -2]

        return np.c_[
            visible.sum(1) / 5,
            second(visible * incoming),
            second(soon * incoming),
            second(out * sight[row, slot]),
            (incoming * out * visible).max(1),
        ]

    X = np.c_[base, angles(f)]
    trigger = z["tick"][keep][row]
    remaining = z["remaining"][keep][row]
    plant = meta["delay"][keep][row] * 64
    dt = z["died"][keep][row, slot]
    died = (dt <= 128) & (dt < plant) & (dt <= remaining)
    ended = (remaining <= 128) & (remaining < plant)
    win = d.win.to_numpy()[row] == (side == 0)
    label = np.full(n, 2)
    ties = 0
    for h, key in enumerate(z["r"][keep][row]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        lag = stamp - trigger[h]
        future = (lag > 0) & (lag <= 128) & (lag < plant[h]) & (lag <= remaining[h])
        assert died[h] == (future & (kind == 1) & (v == slot[h])).any()
        hurt = future & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        if hurt.any():
            start = lag[hurt].min()
            assert start == first[row[h]]
            initial = hurt & (lag == start)
            dealt = (s[initial] == slot[h]).any()
            taken = (v[initial] == slot[h]).any()
            assert dealt or taken
            if dealt and taken:
                ties += 1
            else:
                label[h] = int(taken)
    print(
        "rows, first dealt/taken/other, ties, death, end, won despite death, plant",
        n,
        np.bincount(label),
        ties,
        died.sum(),
        ended.sum(),
        (win & died).sum(),
        (plant <= 128).sum(),
    )
    wt = 1 / np.bincount(rounds)[rounds[row]] / np.bincount(row)[row]
    rounds = rounds[row]
    d = d.iloc[row].reset_index(drop=True)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    rows = []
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
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        blocks = [(tr * wt / wt[tr].mean(), te) for tr, te in masks]
        # Two direction-specific logits against no unique first direction.
        contact = {}
        for name, raw in [("base", design["base"][pick]), ("motion", base), ("angles", X)]:
            features = np.block([[raw, np.zeros_like(raw)], [np.zeros_like(raw), raw]])
            contact[name] = joint(features, np.tile(r, 2), np.repeat([0, 1], n), label, blocks, slots=2)
        for task, target in [("death", died), ("winner", win)]:
            pred = {
                "count": fit(
                    np.c_[np.ones(n), side, enemy.sum(1), enemy.sum(1) == 1],
                    target,
                    None,
                    ids,
                    masks=masks,
                    sample_weight=wt,
                )
            }
            for name, raw in [("base", design["base"][pick]), ("motion", base), ("angles", X)]:
                pred[name] = fit(raw, target, None, ids, masks=masks, sample_weight=wt)
            values = np.zeros((n, 3))
            states = np.eye(3)[:, :2]
            for tr, te in masks:
                events = states[label].copy()
                events[~tr] = 0
                _, coef = fit(
                    np.c_[X, events], target, None, ids, masks=[(tr, te)], sample_weight=wt, coefficients=True
                )
                values[te] = expit((X[te] * coef[te, :-2]).sum(1, keepdims=True) + coef[te, -2:] @ states.T)
            pred["integrated"] = (values * contact["angles"]).sum(1)
            pred["hard"] = values[r, contact["angles"].argmax(1)]
            losses = {k: (v - target) ** 2 for k, v in pred.items()}
            jobs = [
                (
                    task,
                    losses,
                    [
                        ("motion", "base"),
                        ("angles", "motion"),
                        ("integrated", "count"),
                        ("integrated", "angles"),
                        ("integrated", "hard"),
                        ("integrated", "motion"),
                    ],
                )
            ]
            if task == "winner":
                duel = enemy.sum(1) == 1
                left, right = np.where(duel & (side == 0))[0], np.where(duel & (side == 1))[0]
                np.testing.assert_array_equal(row[left], row[right])
                consistent = pred["integrated"].copy()
                consistent[left] = (consistent[left] + 1 - consistent[right]) / 2
                consistent[right] = 1 - consistent[left]
                losses["consistent"] = (consistent - target) ** 2
                jobs[0][2].extend([("consistent", "integrated"), ("consistent", "count")])
            if task == "death":
                jobs.append(
                    (
                        "contact",
                        {k: ((v - np.eye(3)[label]) ** 2).sum(1) for k, v in contact.items()},
                        [("angles", "motion"), ("motion", "base")],
                    )
                )
                for name in ["motion", "angles", "integrated"]:
                    score = pred[name]
                    for cut in [0.2, 0.4, 0.6]:
                        eligible = np.flatnonzero(score >= cut)
                        order = eligible[np.lexsort((-score[eligible], trigger[eligible], rounds[eligible]))]
                        take = order[np.unique(rounds[order], return_index=True)[1]]
                        good = take[died[take]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                cut=cut,
                                calls=len(take),
                                correct=len(good),
                                false=len(take) - len(good),
                                expected=score[take].sum(),
                                positive_rounds=len(np.unique(rounds[died])),
                                lead_s=np.median(dt[good]) / 64 if len(good) else None,
                                half=(dt[good] >= 32).sum(),
                                before_hit_half=((first[row[good]] >= 32) & (first[row[good]] <= dt[good])).sum(),
                            )
                        )
            for metric, loss, pairs in jobs:
                for model, ref in pairs:
                    diff = loss[model] - loss[ref]
                    sums = np.bincount(ids, weights=wt * diff)
                    low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            task=metric,
                            n=n,
                            model=model,
                            ref=ref,
                            brier=wt @ loss[model] / wt.sum(),
                            reference=wt @ loss[ref] / wt.sum(),
                            delta=wt @ diff / wt.sum(),
                            low=low,
                            high=high,
                        )
                    )
    for tag, vals in dict(scores=rows, calls=calls).items():
        pd.DataFrame(vals).to_csv(OUT / f"worldsolocontact16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=study)

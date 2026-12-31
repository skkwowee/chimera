"""Forecast terminal wins and losses separately from continuing casualty states. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjurycrosstrade16 import OUT, data, evaluate, fit, linked, predict
from worldinjuryrisk16 import outcomes


def value(d, bank, win, hits, z, ix, a, b, t, log):
    x = bank["choice"]
    strict, _, old_trade, _ = linked(d, hits, z, ix, a, b, t, log)
    updated = outcomes(z, ix, t, np.zeros(len(d), int), a, b, log, include_end=True)
    deaths, _, trade, _ = linked(d, updated, z, ix, a, b, t, log)
    for key in hits:
        changed = hits[key] != updated[key]
        assert (hits[key][changed] == 999).all()
        np.testing.assert_array_equal(updated[key][changed], z["remaining"][ix][changed])
        print(key, int(changed.sum()))
    assert trade[old_trade].all()
    terminal = (z["remaining"][ix] <= 64) & (z["tick"][ix] + z["remaining"][ix] < z["plant"][ix])
    print("ended, won", terminal.sum(), win[terminal].sum())
    assert (terminal[deaths != strict]).all()
    pose = z["x"][ix, np.flatnonzero(z["off"] == 0).item()]
    live = pose[:, :, 5] > 0
    ours = (live & (np.arange(10) // 5 == b[:, None] // 5)).sum(1)
    theirs = live.sum(1) - ours
    r = np.arange(len(d))
    hp = pose[r, b, 5] / 100
    enemy_hp = pose[r, a, 5] / 100
    one = (ours == 1) & (theirs == 1)
    strong = np.c_[x, ours == 1, theirs == 1, one, (ours == 1) * hp, (theirs == 1) * enemy_hp, one * hp, one * enemy_hp]
    print("alone, opposing solo, duel", (ours == 1).sum(), (theirs == 1).sum(), one.sum())
    assert np.all(z["remaining"][ix] > 0)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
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
        pred = {}
        continuation = {}
        losses = {}
        bits = deaths + 4 * terminal
        net = np.tile([0.0, 1.0, -1.0, 0.0], 2)
        end = np.repeat([0.0, 1.0], 4)
        for tag, design in [("plain", x), ("solo", strong)]:

            def logistic(target, group, design=design, masks=masks):
                return fit(design, target, None, ids, masks=[(tr & group, te) for tr, te in masks], sample_weight=wt)

            pred[tag + "_direct"] = logistic(win, np.ones(len(d), bool))
            result = predict(design, win, np.eye(8)[bits], np.ones(len(d)), train * wt, test, details=True)
            pred[tag + "_neural"] = result[:, 0]
            pred[tag + "_aux"] = result[:, 1]
            pred[tag + "_joint"] = result[:, 2]
            probs = result[:, 7:]
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
            # One terminal winner classifier trained only on endings. Preserve the
            # original preplant stop: plants join continuation with casualties censored at plant.
            p_end = probs[:, 4:].sum(1)
            win_end = logistic(win, terminal)
            win_live = logistic(win, ~terminal)
            states = np.c_[probs[:, :4], p_end * (1 - win_end), p_end * win_end]
            np.testing.assert_allclose(states.sum(1), 1, atol=1e-6)
            pred[tag + "_simple"] = states[:, 5] + states[:, :4].sum(1) * win_live
            for suffix, events, group in [
                ("explicit", np.c_[net, end, end * net], np.ones(len(d), bool)),
                ("branch", net[:, None], ~terminal),
            ]:
                values = np.zeros((len(d), 8))
                for tr, te in masks:
                    use = tr & group
                    observed = events[bits].copy()
                    observed[~use] = 0
                    _, coef = fit(
                        np.c_[design, observed], win, None, ids, masks=[(use, te)], sample_weight=wt, coefficients=True
                    )
                    width = design.shape[1]
                    values[te] = expit(
                        (design[te] * coef[te, :width]).sum(1, keepdims=True) + coef[te, width:] @ events.T
                    )
                if suffix == "explicit":
                    score = (probs * values).sum(1)
                else:
                    mass = states[:, :4].sum(1)
                    assert (mass > 0).all()
                    continuation[tag] = (states[:, :4] * values[:, :4]).sum(1) / mass
                    score = states[:, 5] + mass * continuation[tag]
                    if tag == "solo":
                        pred["mixed"] = states[:, 5] + mass * continuation["plain"]
                    for cut in [0.4, 0.6, 0.8]:
                        strength = states[:, 4:].max(1)
                        eligible = np.flatnonzero(strength >= cut)
                        order = eligible[np.lexsort((-strength[eligible], t[eligible], rounds[eligible]))]
                        take = order[np.unique(rounds[order], return_index=True)[1]]
                        good = take[terminal[take] & (states[take, 4:].argmax(1) == win[take])]
                        lead = z["remaining"][ix[good]]
                        calls.append(
                            dict(
                                split=split,
                                model=tag,
                                cut=cut,
                                calls=len(take),
                                correct=len(good),
                                false=len(take) - len(good),
                                expected=strength[take].sum(),
                                positive_rounds=len(np.unique(rounds[terminal])),
                                lead_s=np.median(lead) / 64 if len(good) else None,
                                quarter=(lead >= 16).sum(),
                            )
                        )

                pred[tag + "_" + suffix] = score
            losses[tag + "_terminal"] = (p_end - terminal) ** 2
            losses[tag + "_fastwin"] = (states[:, 5] - terminal * win) ** 2
            losses[tag + "_fastloss"] = (states[:, 4] - terminal * (1 - win)) ** 2
        assert all(np.isfinite(p).all() and (p >= 0).all() and (p <= 1.000001).all() for p in pred.values())
        losses.update({k: (v - win) ** 2 for k, v in pred.items()})
        pairs = [
            ("solo_" + k, "plain_" + k)
            for k in ["direct", "explicit", "branch", "simple", "terminal", "fastwin", "fastloss"]
        ]
        pairs.extend([("mixed", k) for k in ["plain_branch", "solo_branch", "solo_direct"]])
        for tag in ["plain", "solo"]:
            pairs.extend(
                [
                    (tag + "_" + m, tag + "_" + ref)
                    for m, ref in [
                        ("branch", "direct"),
                        ("branch", "simple"),
                        ("branch", "explicit"),
                        ("explicit", "direct"),
                        ("joint", "neural"),
                        ("joint", "aux"),
                    ]
                ]
            )
        for model, ref in pairs:
            loss, other = losses[model], losses[ref]
            diff = loss - other
            sums = np.bincount(ids, weights=wt * diff)
            low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=model,
                    ref=ref,
                    n=len(d),
                    rounds=rounds.max() + 1,
                    brier=wt @ loss / wt.sum(),
                    reference=wt @ other / wt.sum(),
                    delta=wt @ diff / wt.sum(),
                    low=low,
                    high=high,
                )
            )
    pd.DataFrame(calls).to_csv(OUT / "worldinjurybranch16_calls.csv", index=False, float_format="%.10f")
    pd.DataFrame(rows).to_csv(OUT / "worldinjurybranch16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=value, with_log=True))

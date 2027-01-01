"""Compare first calls after injury or observed death on a common round budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaywho16 import OUT, choose, fit, main


def updates(d, lead, m, i, j):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    stats = np.zeros((*m.shape, 4))
    seen = set()
    unique = np.zeros(len(d), bool)
    clock = d.clock.to_numpy()
    for h in np.argsort(clock, kind="stable"):
        if lead[h] > 64:
            continue
        key = d.key.iloc[h]
        tick = clock[h] + lead[h]
        signature = (key, tick, i[h], j[h])
        if signature in seen:
            continue
        seen.add(signature)
        unique[h] = True
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, a, v, gun, kind, hp = log[lo:hi].T
        assert ((t == tick) & (kind == 1) & (a == i[h]) & (v == j[h]) & (gun == 1)).sum() == 1
        live = (t <= tick) & (t > clock[h])
        hurt = (kind == 0) & (hp > 0) & (gun == 1)
        for col, (slot, mask) in enumerate(
            [(a, (kind == 2) & (gun == 1)), (a, kind == 3), (a, hurt & (v == i[h])), (v, hurt & (a == i[h]))]
        ):
            sel = live & mask & (slot >= 0) & (slot < 10)
            np.maximum.at(stats[h, :, col], slot[sel], np.exp((t[sel] - tick) / 16))
    print("eligible, distinct", sum(lead <= 64), unique.sum(), flush=True)
    return unique, stats * m[:, :, None]


def run():
    scores, calls = [], []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaywho16_calls.csv")

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        eligible, stats = updates(d, lead, m, i, j)
        event = who >= 0
        groups = np.unique(d.key, return_inverse=True)[1]
        fit_masks = [(tr & eligible, te) for tr, te in folds]
        base = np.c_[np.ones(len(d)), state]
        updated = np.c_[base, lead.clip(max=64) / 64, stats.max(1)]
        probabilities = [risk]
        for design in [base, updated]:
            probabilities.append(fit(design, event.astype(float), None, series, masks=fit_masks, sample_weight=wt))
        new = np.concatenate([features, stats], axis=2)
        revised = choose(new, m, event & eligible, truth, wt, fit_masks, np.ones((1, new.shape[-1])))[0]
        forecasts = [risk[:, None] * choice, probabilities[1][:, None] * choice, probabilities[2][:, None] * revised]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        weight = wt * eligible
        den = np.bincount(series, weights=weight)[sample].sum(1)
        losses = [((q - truth) ** 2).sum(1) for q in forecasts]
        for k, name in enumerate(["injury", "death", "update"]):
            q = forecasts[k]
            delta = np.bincount(series, weights=weight * (losses[-1] - losses[k]))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    model=name,
                    n=eligible.sum(),
                    positive=(eligible & event).sum(),
                    brier=np.average(losses[k], weights=weight),
                    update_minus_model=delta.sum() / weight.sum(),
                    low=low,
                    high=high,
                )
            )
            offset = lead if k else np.zeros_like(lead)
            clock = d.clock.to_numpy() + offset
            prob = q.max(1)
            actor = q.argmax(1)
            active = eligible if k else np.ones(len(d), bool)
            order = np.lexsort((-prob, clock))
            for cutoff in (0.1, 0.3, 0.5):
                sel = order[(prob[order] >= cutoff) & active[order]]
                sel = sel[np.unique(groups[sel], return_index=True)[1]]
                hits = sel[actor[sel] == who[sel]]
                remaining = response[hits] - offset[hits]
                assert (remaining > 0).all()
                if k == 0 and cutoff == 0.1:
                    old = prior.query("split==@split and model=='ready'").iloc[0]
                    assert (len(sel), len(hits)) == (old.alerts, old.correct)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        cutoff=cutoff,
                        rounds=len(np.unique(groups)),
                        positive_rounds=len(np.unique(groups[event])),
                        alerts=len(sel),
                        correct=len(hits),
                        errors=len(sel) - len(hits),
                        expected=prob[sel].sum(),
                        median_seconds=np.median(remaining) / 64 if len(hits) else np.nan,
                        half_second=(remaining >= 32).sum(),
                    )
                )
        print(scores[-2], flush=True)

    main(evaluate)
    for k, table in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / f"worldrelaywait16_{k}.csv", index=False)


if __name__ == "__main__":
    run()

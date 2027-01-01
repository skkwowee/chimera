"""Compare forecasts at death and the next sampled pose on the original trade deadline."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaytrade16 import degrees, rays, read
from worldrelaywait16 import OUT, choose, fit, main, updates


def snapshots(d, lead, m, i, eligible):
    z = read()
    r = np.flatnonzero(eligible)
    src = d.source_row.to_numpy()[r]
    np.testing.assert_array_equal(d.clock.to_numpy()[r], z["tick"][src] + 8)
    np.testing.assert_array_equal(i[r], z["i"][src])
    next_idx = np.searchsorted(z["off"], 8 + lead[r], side="right")
    result = []
    for index in [next_idx - 1, next_idx]:
        h = z["off"][index]
        pose = z["x"][src, index]
        live = pose[:, :, 5] > 0
        active = np.zeros(len(d), bool)
        local = np.arange(len(r))
        valid = m[r] & live
        active[r] = (z["remaining"][src] > h) & live[local, i[r]] & valid.any(1)
        delay = np.zeros(len(d), int)
        delay[r] = h - 8 - lead[r]
        current = m.copy()
        current[r] = valid
        current[~active] = m[~active]
        wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, (z["tick"][src] + h - z["start"][src]) / 64)
        visible = wall & ~smoke & (pose[:, :, 14, None] < 0.1)
        aim = np.exp(-degrees(pose) / 16)
        access = visible[local, :, i[r]]
        focus = aim[local, :, i[r]]
        reverse = visible[local, i[r], :] * aim[local, i[r], :]
        distance = np.linalg.norm(pose[:, :, :3] - pose[local, i[r], None, :3], axis=2)
        extra = np.zeros((len(d), 10, 5))
        extra[r] = np.stack([np.exp(-distance / 600), access, focus, access * focus, reverse], axis=2)
        result.append((active, current, delay, extra))
        print("active delay", active.sum(), np.quantile(delay[r], [0, 0.5, 1]), flush=True)
    assert (result[0][2][r] <= 0).all() and (result[1][2][r] > 0).all()
    return result


def run():
    scores, calls, cache = [], [], []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaywait16_calls.csv")

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            eligible, stats = updates(d, lead, m, i, j)
            cache.append((eligible, stats, snapshots(d, lead, m, i, eligible)))
        eligible, stats, poses = cache[0]
        event = who >= 0
        groups = np.unique(d.key, return_inverse=True)[1]
        base = np.c_[np.ones(len(d)), state, lead.clip(max=64) / 64, stats.max(1)]
        original = np.concatenate([features, stats], axis=2)
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        for stage, (active, live, delay, extra) in enumerate(poses):
            wait = np.maximum(delay, 0)
            assert (response[active & event] > (lead + wait)[active & event]).all()
            assert live[np.flatnonzero(active & event), who[active & event]].all()
            if stage == 0:
                assert np.array_equal(active, eligible)
            fit_masks = [(tr & active, te) for tr, te in folds]
            losses = []
            for fresh in [False, True]:
                name = [["death", "latest"], ["wait", "next"]][stage][fresh]
                design = np.c_[base, wait / 16] if stage else base
                actors = original
                if fresh:
                    actors = np.concatenate([actors, extra], axis=2)
                    design = np.c_[design, (extra * live[:, :, None]).max(1)]
                p = fit(design, event.astype(float), None, series, masks=fit_masks, sample_weight=wt)
                q = (
                    choose(actors, live, event & active, truth, wt, fit_masks, np.ones((1, actors.shape[2])))[0]
                    * p[:, None]
                )
                losses.append(((q - truth) ** 2).sum(1))
                prob = q.max(1)
                actor = q.argmax(1)
                order = np.lexsort((-prob, d.clock.to_numpy() + lead + wait))
                for cutoff in (0.1, 0.3, 0.5):
                    sel = order[active[order] & (prob[order] >= cutoff)]
                    sel = sel[np.unique(groups[sel], return_index=True)[1]]
                    hits = sel[actor[sel] == who[sel]]
                    remaining = response[hits] - lead[hits] - wait[hits]
                    if name == "death":
                        old = prior.query("split==@split and model=='update' and cutoff==@cutoff").iloc[0]
                        assert (len(sel), len(hits)) == (old.alerts, old.correct)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            cutoff=cutoff,
                            positive_rounds=len(np.unique(groups[event])),
                            missed=(event & ~active).sum(),
                            alerts=len(sel),
                            correct=len(hits),
                            errors=len(sel) - len(hits),
                            expected=prob[sel].sum(),
                            median_seconds=np.median(remaining) / 64,
                            half_second=(remaining >= 32).sum(),
                        )
                    )
            weight = wt * active
            den = np.bincount(series, weights=weight)[sample].sum(1)
            delta = np.bincount(series, weights=weight * (losses[1] - losses[0]))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    model=name,
                    n=active.sum(),
                    positive=(active & event).sum(),
                    brier=np.average(losses[1], weights=weight),
                    reference=np.average(losses[0], weights=weight),
                    delta=delta.sum() / weight.sum(),
                    low=low,
                    high=high,
                )
            )
        print(scores[-2:], flush=True)

    main(evaluate)
    for k, table in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / f"worldrelaypose16_{k}.csv", index=False)


if __name__ == "__main__":
    run()

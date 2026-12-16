"""Reallocate predicted singleton mass before observing any future roster changes."""

import numpy as np
import pandas as pd
from candidate15 import construct
from onechange15 import fit, inputs
from reconcile15 import reconcile
from sixscene15 import update
from swing15 import DEST, load_forecasts, partition, weights
from transitions15 import targets


def main():
    from features14 import development

    dev, truth, models = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    t, link = targets(d, h, r)
    full = (h[:, -1, :, 5] > 0).all(1)
    ids = np.flatnonzero(full)
    testids = ids[ids < len(dev)]
    single = ((t[ids, :, 1] == 0).sum(1) == 1) & np.isin(y[ids], [0, 2])
    label = (t[ids, :, 1] == 0).argmax(1)
    state, move = inputs(h[ids], r[ids])
    splits = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr = np.flatnonzero(np.isin(ids, train) & single)
        assert np.isin(link[ids[tr]], train).all()
        splits.append((tr, np.flatnonzero(np.isin(ids, test))))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(testids)))
    endpoint = update(
        construct(models["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    )[testids].astype(float)
    team = endpoint[:, :3].copy()
    team /= team.sum(1, keepdims=True)
    players = np.mean(
        [
            np.load(DEST / f"{k}-players-strong.npy")[testids].astype(float)
            for k in ("permutation", "repeatpermutation")
        ],
        0,
    )
    players /= players.sum(2, keepdims=True)
    reference, prior = reconcile(players, np.ones(players.shape[:2], bool), team)
    p = players[:, :, 0]
    mass = (1 - p).prod(1, keepdims=True) * p / (1 - p)
    mass = mass.reshape(-1, 2, 5) * (team[:, [0, 2]] / prior[:, [0, 2]])[:, :, None]
    assert (mass.sum((1, 2)) <= 1 + 1e-8).all()
    obs = link[testids] >= 0
    frame = dev.iloc[testids[obs]]
    w = weights(frame)
    target = t[testids[obs], :, 1]
    assert (target >= 0).all()

    def loss(prob):
        q = prob[obs]
        return dict(
            status=((q[:, :, 0] - (target == 0)) ** 2).mean(1),
            player=((q - np.eye(5)[target]) ** 2).sum(2).mean(1),
            log=-np.log(np.take_along_axis(q, target[:, :, None], 2)).mean((1, 2)),
        )

    results = {"reference": loss(reference)}
    forecasts = {"reference": endpoint}

    def reallocate(name, side):
        modified = endpoint.copy()
        diff = 0.25 * (mass.sum((1, 2))[:, None] * side - mass.sum(2))
        modified[:, [0, 2]] += diff * endpoint[:, :3].sum(1, keepdims=True)
        assert (modified >= 0).all()
        np.testing.assert_allclose(modified.sum(1), 1, atol=1e-6)
        forecasts[name] = modified

    for mode in ("state", "speed", *(f"swap{i}" for i in range(1, 5))):
        x = state
        if mode != "state":
            speed = move[:, :, ::4].reshape(len(ids), 2, 5, 3)
            k = 0 if mode == "speed" else int(mode[-1])
            x = np.concatenate([x, np.roll(speed, k, axis=2).reshape(len(ids), 10, 3)], 2)
        q = np.full_like(p, np.nan)
        for tr, te in splits:
            q[te] = fit(x, label, tr, te)
        q = q.reshape(-1, 2, 5)
        reallocate(mode, q.sum(2))
        if mode in ("state", "speed"):
            team_x = x.reshape(len(ids), 2, 5, -1).mean(2)
            side = np.full((len(testids), 2), np.nan)
            for tr, te in splits:
                side[te] = fit(team_x, label // 5, tr, te)
            reallocate(mode + "_mean", side)
        shift = 0.25 * (mass.sum(2, keepdims=True) * q / q.sum(2, keepdims=True) - mass)
        np.testing.assert_allclose(shift.sum(2), 0, atol=1e-10)
        adjusted = reference.copy()
        adjusted[:, :, 0] += shift.reshape(-1, 10)
        adjusted[:, :, 1:] *= ((1 - adjusted[:, :, 0]) / (1 - reference[:, :, 0]))[:, :, None]
        assert (adjusted > 0).all()
        np.testing.assert_allclose(adjusted.sum(2), 1)
        results[mode] = loss(adjusted)
    team_rows = []
    for task, mask in [("endpoint", np.ones(len(testids), bool)), ("direction", np.isin(truth[testids], [0, 2]))]:
        subset = dev.iloc[testids[mask]]
        wt = weights(subset)
        actual = truth[testids[mask]]
        costs = {}
        for key, prediction in forecasts.items():
            a = prediction[mask]
            costs[key] = (
                ((a - np.eye(5)[actual]) ** 2).sum(1)
                if task == "endpoint"
                else (a[:, 2] / a[:, [0, 2]].sum(1) - (actual == 2)) ** 2
            )
        costs["rotated"] = np.mean([costs[f"swap{i}"] for i in range(1, 5)], 0)
        for key in ("state", "speed", "state_mean", "speed_mean", "rotated"):
            by = pd.Series(wt * (costs["reference"] - costs[key])).groupby(subset.series.to_numpy()).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            team_rows.append(
                dict(
                    task=task,
                    recipe=key,
                    windows=len(actual),
                    reference=wt @ costs["reference"],
                    brier=wt @ costs[key],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                )
            )
    team_table = pd.DataFrame(team_rows)
    print(team_table.round(7).to_string(index=False))
    team_table.to_csv(DEST / "singlemass_team.csv", index=False)
    rows = []
    for metric in results["reference"]:
        scores = {k: v[metric] for k, v in results.items()}
        scores["rotated"] = np.mean([scores[f"swap{i}"] for i in range(1, 5)], 0)
        for base in ("reference", "state", "rotated"):
            by = pd.Series(w * (scores[base] - scores["speed"])).groupby(frame.series.to_numpy()).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    control=base,
                    predicted=len(testids),
                    linked=len(frame),
                    single_mass=w @ mass[obs].sum((1, 2)),
                    reference=w @ scores[base],
                    speed=w @ scores["speed"],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "singlemass.csv", index=False)


if __name__ == "__main__":
    main()

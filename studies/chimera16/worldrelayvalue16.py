"""Nested trade and responder forecasts for killer-side round victory. Development only."""

import numpy as np
import pandas as pd
from worldrelayview16 import OUT, choose, controls, fit, main, read, rotate, updates


def resources(d, active, lead, i, j, m):
    z = read()
    r = np.flatnonzero(active)
    src = d.source_row.to_numpy()[r]
    idx = np.searchsorted(z["off"], 8 + lead[r], side="right") - 1
    h = z["off"][idx]
    pose = z["x"][src, idx]
    hp = pose[:, :, 5].copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for t, k in enumerate(d.key.to_numpy()[r]):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, tick, _, v, _, kind, amount = log[lo:hi].T
        valid = (
            (tick > z["tick"][src[t]] + h[t])
            & (tick <= d.clock.iloc[r[t]] + lead[r[t]])
            & (v >= 0)
            & (v < 10)
            & (kind == 0)
            & (amount > 0)
        )
        np.subtract.at(hp[t], v[valid], amount[valid])
    hp = np.maximum(hp, 0)
    hp[np.arange(len(r)), j[r]] = 0
    live = hp > 0
    assert (live & m[r]).sum() == m[r].sum()
    own = live & (np.arange(10) // 5 == i[r, None] // 5)
    assert own[np.arange(len(r)), i[r]].all()

    def team(mask):
        return np.c_[mask.sum(1) / 5, (hp * mask).sum(1) / 500, (pose[:, :, 7] * mask).sum(1) / 25000]

    state = np.zeros((len(d), 7))
    state[r] = np.c_[team(own), team(m[r]), hp[np.arange(len(r)), i[r]] / 100]
    attrs = np.zeros((len(d), 10, 2))
    attrs[r] = np.stack([hp / 100, pose[:, :, 7] / 5000], axis=2)
    refreshed = np.zeros(len(d), bool)
    refreshed[r] = (h > 8) & (m[r].sum(1) > 1)
    return state, attrs, refreshed


def run():
    scores, cache = [], []

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            active, stats = updates(d, lead, m, i, j)
            variants = controls(d, lead, m, i, active)
            cache.append((active, stats, variants, *resources(d, active, lead, i, j, m)))
        active, stats, variants, post, attrs, refreshed = cache[0]
        event = who >= 0
        y = (d.win.to_numpy() == (i < 5)).astype(float)
        base = np.c_[np.ones(len(y)), state, lead.clip(max=64) / 64, stats.max(1), post]
        designs = {k: np.c_[base, (variants[k] * m[:, :, None]).max(1)] for k in ["actual", "helper", "swap"]}
        actors = np.concatenate([features, stats, variants["actual"]], axis=2)
        values = np.concatenate([attrs, variants["actual"][:, :, [0, 4]]], axis=2)
        pred = {}
        for tr, te in folds:
            tr = tr & active
            te = te & active
            if not te.any():
                continue
            subsets = [(tr, te)]
            for k in range(3):
                inner = tr & (series % 3 != k)
                held = tr & (series % 3 == k)
                assert not np.isin(series[inner], series[held | te]).any()
                subsets.append((inner, held))
            forecasts = {}
            for name, design in designs.items():
                p = fit(design, event.astype(float), None, series, masks=subsets, sample_weight=wt)
                assert np.isfinite(p[tr | te]).all()
                forecasts[name] = np.nan_to_num(p)
            # Rows excluded by outer map/team splits have zero fitting weight.
            use = tr | te
            conditional = choose(
                actors, m, event & tr, truth, wt, subsets + [(tr, ~use)], np.ones((1, actors.shape[2]))
            )[0]
            swapped = conditional[np.arange(len(y))[:, None], rotate(m)] * m
            np.testing.assert_allclose(swapped.sum(1), 1, atol=1e-6)
            direct = designs["actual"]
            linked = np.c_[direct, forecasts["actual"]]
            models = dict(
                direct=direct,
                risk=linked,
                frozen=np.c_[direct, forecasts["helper"]],
                swap=np.c_[direct, forecasts["swap"]],
            )
            for name, prob in [("actor", conditional), ("wrong", swapped), ("uniform", m / m.sum(1, keepdims=True))]:
                expected = (prob[:, :, None] * values).sum(1) * forecasts["actual"][:, None]
                models[name] = np.c_[linked, expected]
            for name, design in models.items():
                output = pred.setdefault(name, np.full(len(y), np.nan))
                output[te] = fit(design, y, None, series, masks=[(tr, te)], sample_weight=wt)[te]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        for scope, mask in [("all", active), ("refreshed_multiple", refreshed)]:
            weight = wt * mask
            den = np.bincount(series, weights=weight)[sample].sum(1)
            losses = {}
            for name, p in pred.items():
                assert np.isfinite(p[active]).all()
                losses[name] = (np.nan_to_num(p) - y) ** 2
            for test, refs in [
                ("risk", ["direct", "frozen", "swap"]),
                ("actor", ["direct", "risk", "wrong", "uniform"]),
            ]:
                for ref in refs:
                    delta = np.bincount(series, weights=weight * (losses[test] - losses[ref]))
                    low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                    scores.append(
                        dict(
                            split=split,
                            scope=scope,
                            n=mask.sum(),
                            model=test,
                            ref=ref,
                            brier=np.average(losses[test], weights=weight),
                            reference=np.average(losses[ref], weights=weight),
                            delta=delta.sum() / weight.sum(),
                            low=low,
                            high=high,
                        )
                    )
        print(scores[-14], flush=True)

    main(evaluate)
    pd.DataFrame(scores).to_csv(OUT / "worldrelayvalue16_scores.csv", index=False)


if __name__ == "__main__":
    run()

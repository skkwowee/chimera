"""Round value after the first nonlethal hit. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldhitrelay16 import OUT, joint, main, run
from worldrepeatwin16 import aggregate, fit
from worldsiteaccess16 import distances, features


def deaths(d, stop, delay):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    victim = np.full(len(d), 10)
    source = np.full(len(d), -1)
    for j, (idx, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        if stop[j] - delay[j] > 64 or t + stop[j] >= plant:
            continue
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, v, _, kind, _ = log[lo:hi].T
        a = np.flatnonzero((tick == t + stop[j]) & (kind == 1))
        if len(a) == 1 and 0 <= v[a[0]] < 10:
            source[j] = s[a[0]]
            victim[j] = v[a[0]]
    return victim, source


def score(d, b, stop, delay, age, who, actor, lead, x, r, i, bank, *, audit=None):
    n = len(d)
    row = np.arange(n)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    victim, source = deaths(d, stop, delay)
    y = np.where(lead <= 64, actor, 10)
    assert (y < 10).sum() == 97
    strict = np.where(delay + lead < stop, y, 10)
    print(
        "inclusive, strict, finish",
        (y < 10).sum(),
        (strict < 10).sum(),
        ((y < 10) & (source == y) & (victim == b)).sum(),
        flush=True,
    )
    live = x[:, :, 5] > 0
    assert live[victim < 10, victim[victim < 10]].all()
    side = b >= 5
    win = d.win.to_numpy() == side
    route = distances(d, x)[0]
    own = np.arange(10) // 5 != b[:, None] // 5
    state = [np.ones(n), side, age / 6400]
    for mask in (own, ~own):
        use = mask & live
        state.extend(
            [use.sum(1)] + [(use * x[:, :, c]).sum(1) / scale for c, scale in ((5, 100), (6, 100), (7, 5000), (14, 3))]
        )
    context = np.c_[
        np.column_stack(state),
        np.column_stack(features(route)) * (2 * side.astype(float) - 1)[:, None],
        x[row, b, 5] / 100,
        x[row, who, 5] / 100,
        delay / 64,
    ]
    u, v = np.where(live)
    dist = np.linalg.norm(x[u, v, :3] - x[u, b[u], :3], axis=1)
    z = np.c_[
        np.ones(len(v)), own[u, v], v == who[u], v == b[u], x[u, v, 5] / 100, x[u, v, 14] / 3, np.exp(-dist / 600)
    ]
    slots = np.arange(10)
    kind = np.where(slots == b[:, None], 0, np.where(slots == who[:, None], 1, np.where(own, 2, 3)))
    obs = np.where(victim == 10, 4, kind[row, victim % 10])
    if audit is not None:
        return audit(d, delay, age, x, r, bank, u, v, z, context, kind, obs, victim, win, stop)
    rows = []
    events = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:

        def mix(base, weights, labels, fold=fold):
            flags = np.eye(weights.shape[1])[:, :-1]
            np.testing.assert_allclose(weights.sum(1), 1)
            _, coef = fit(np.c_[base, flags[labels]], win, fold, series, coefficients=True)
            raw = (base * coef[:, : base.shape[1]]).sum(1)
            return (weights * expit(raw[:, None] + np.c_[coef[:, base.shape[1] :], np.zeros(n)])).sum(1)

        for name in ("base", "aim"):
            design = bank[name]
            base = np.c_[context, aggregate(design[:, 1:], r, n), aggregate(z[:, 1:], u, n)]
            forecasts = dict(direct=fit(base, win, fold, series))
            for key, label in [("death", np.full(n, 10)), ("inclusive", y), ("strict", strict)]:
                active = label < 10
                q = joint(z, u, v, victim, series, fold, sample_weight=(~active).astype(float))
                weights = np.column_stack([(q[:, :10] * (kind == j)).sum(1) for j in range(4)] + [q[:, 10]])
                if key == "death":
                    forecasts[key] = mix(base, weights, obs)
                    continue
                p = joint(design, r, i, label, series, fold)
                prob = 1 - p[:, 10]
                events.append(
                    dict(
                        split=split,
                        features=name,
                        rule=key,
                        n=n,
                        follow=active.sum(),
                        killer=((~active) & (obs == 0)).sum(),
                        shooter=((~active) & (obs == 1)).sum(),
                        teammate=((~active) & (obs == 2)).sum(),
                        other=((~active) & (obs == 3)).sum(),
                        residual=((~active) & (obs == 4)).sum(),
                        expected=prob.sum(),
                        nll=-np.log(p[row, label]).mean(),
                        brier=((prob - active) ** 2).mean(),
                    )
                )
                forecasts[key] = mix(base, np.c_[prob, p[:, 10]], (~active).astype(int))
                forecasts[key + "_death"] = mix(
                    base, np.c_[prob, weights * p[:, 10, None]], np.where(active, 0, obs + 1)
                )
            errors = {key: (pred - win) ** 2 for key, pred in forecasts.items()}
            for model, ref in [
                ("death", "direct"),
                ("inclusive", "direct"),
                ("strict", "direct"),
                ("inclusive_death", "death"),
                ("strict_death", "death"),
                ("strict_death", "direct"),
            ]:
                diff = errors[model] - errors[ref]
                sums = np.bincount(ids, weights=diff)
                low, high = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        features=name,
                        model=model,
                        ref=ref,
                        n=n,
                        brier=errors[model].mean(),
                        baseline=errors[ref].mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    for suffix, data in [("scores", rows), ("events", events)]:
        pd.DataFrame(data).to_csv(OUT / f"worldrelaywin16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(run, audit=score), with_state=True)

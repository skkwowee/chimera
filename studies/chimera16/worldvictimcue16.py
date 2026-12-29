"""Per-player exposure and recent shots at the first return hit. Development spectators."""

from functools import partial

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from scipy.special import expit
from worldburstpair16 import rotate, tempo
from worldrelaywin16 import OUT, aggregate, fit, joint, main, run, score


def cues(d, delay, age, x, lag):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    shots = np.zeros((len(d), 10, 32), bool)
    damage = np.zeros((len(d), 10, 2))
    for j, (idx, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - (t + delay[j])
        use = (dt <= 0) & (dt > -32) & (gun == 1) & (s >= 0) & (s < 10)
        fire = use & (kind == 2)
        shots[j, s[fire], dt[fire] + 31] = True
        hit = use & (kind == 0) & (hp > 0) & (v >= 0) & (v < 10) & (s // 5 != v // 5)
        np.add.at(damage[j, :, 0], s[hit], hp[hit] / 100)
        np.add.at(damage[j, :, 1], v[hit], hp[hit] / 100)
    wall, smoke = rays(d, x, (age - lag) / 64)
    teams = np.arange(10) // 5
    ready = wall & ~smoke & (x[:, :, 14, None] < 0.1) & (teams[:, None] != teams[None, :])
    aim = np.exp(-degrees(x) / 16) * ready
    incoming = aim.transpose(0, 2, 1)
    sight = np.stack(
        [
            ready.any(1),
            ready.any(2),
            incoming.max(2),
            aim.max(2),
            np.sort(incoming, axis=2)[:, :, -2],
            (incoming * (1 - aim)).max(2),
        ],
        2,
    )
    return sight, tempo(shots), damage


def audit(d, delay, age, x, r, bank, u, v, z, context, kind, obs, victim, win, stop, *, configure=None):
    n = len(d)
    row = np.arange(n)
    lag = aggregate(bank["base"][:, 5:6], r, n).ravel() * 32
    assert np.all(lag == np.round(lag)) and (lag == 0).sum() == 472
    sight, fire, hp = cues(d, delay, age, x, lag)
    live = x[:, :, 5] > 0
    peer = rotate(live)[u, v]
    assert live[u, peer].all() and (peer // 5 == v // 5).all()
    allcue = np.concatenate([sight, fire, hp], 2)
    base = np.c_[context, aggregate(bank["aim"][:, 1:], r, n), aggregate(z[:, 1:], u, n)]
    role = np.zeros((n, 4, allcue.shape[2]))
    np.maximum.at(role, (u, kind[u, v]), allcue[u, v])
    detailed = np.c_[base, role.reshape(n, -1)]
    common = np.c_[z, lag[u] / 32]
    inputs = dict(
        old=z,
        lag=common,
        sight=np.c_[common, sight[u, v]],
        fire=np.c_[common, sight[u, v], fire[u, v]],
        full=np.c_[common, allcue[u, v]],
        swap=np.c_[common, allcue[u, peer]],
    )
    refs = dict(old="old", lag="old", sight="lag", fire="sight", full="fire", swap="full")
    designs = dict(original=base, detailed=detailed)
    comparisons = [
        ("old", "direct"),
        ("sight", "old"),
        ("fire", "sight"),
        ("full", "old"),
        ("full", "direct"),
        ("swap", "full"),
    ]
    prefix = "worldvictimcue16"
    if configure is not None:
        designs, inputs, refs, comparisons, prefix = configure(
            d, delay, lag, x, r, bank, u, v, z, context, kind, role, inputs
        )
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))

    def bounds(diff, m):
        sums = np.bincount(ids, weights=diff * m)
        counts = np.bincount(ids, weights=m)
        return np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])

    rows = []
    events = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        probs = {}
        losses = {}
        for name, mat in inputs.items():
            q = joint(mat, u, v, victim, series, fold)
            probs[name] = np.column_stack([(q[:, :10] * (kind == j)).sum(1) for j in range(4)] + [q[:, 10]])
            np.testing.assert_allclose(probs[name].sum(1), 1)
            losses[name] = -np.log(q[row, victim])
            diff = losses[name] - losses[refs[name]]
            for group, m in dict(all=np.ones(n, bool), exact=lag == 0, older=lag > 0).items():
                low, high = bounds(diff, m)
                correct = q[:, :10].argmax(1) == victim
                pred = q[:, :10].max(1)
                call = m & (pred >= 0.7)
                events.append(
                    dict(
                        split=split,
                        group=group,
                        model=name,
                        ref=refs[name],
                        n=m.sum(),
                        events=(m & (victim < 10)).sum(),
                        nll=losses[name][m].mean(),
                        delta=diff[m].mean(),
                        low=low,
                        high=high,
                        correct=(correct & m).sum(),
                        calls=call.sum(),
                        expected=pred[call].sum(),
                        false=(call & ~correct).sum(),
                        quarter=(call & correct & (stop - delay >= 16)).sum(),
                    )
                )
        for state, design in designs.items():
            direct = fit(design, win, fold, series)
            _, coef = fit(np.c_[design, np.eye(5)[obs, :4]], win, fold, series, coefficients=True)
            raw = (design * coef[:, :-4]).sum(1)
            branches = expit(raw[:, None] + np.c_[coef[:, -4:], np.zeros(n)])
            errors = dict(
                direct=(direct - win) ** 2, **{key: ((p * branches).sum(1) - win) ** 2 for key, p in probs.items()}
            )
            for name, ref in comparisons:
                diff = errors[name] - errors[ref]
                low, high = bounds(diff, np.ones(n, bool))
                rows.append(
                    dict(
                        split=split,
                        state=state,
                        model=name,
                        ref=ref,
                        brier=errors[name].mean(),
                        baseline=errors[ref].mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    for suffix, data in [("events", events), ("scores", rows)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(run, audit=partial(score, audit=audit)), with_state=True)

"""Predict two successive trade identities jointly or in stages at the first death. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldreturnangle16 import OUT, degrees, joint, main, rays


def study(d, u, i, k, now, own, other, peer, designs, y, delay, *, extension=None, winner=None):
    n = len(y)
    row = np.arange(n)
    t = d.kill_tick.to_numpy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    second = np.full(n, 10)
    slot = np.arange(10)
    eligible = (now[:, :, 5] > 0) & (slot // 5 == k[:, None] // 5) & (slot != k[:, None])
    for j in np.flatnonzero(y < 10):
        key = d.kill_row.iloc[j]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, s, v, _, kind, _ = log[lo:hi].T
        dt = stamp - t[j] - delay[j]
        assert ((kind == 1) & (dt == 0) & (s == y[j]) & (v == k[j])).any()
        ok = (
            (kind == 1)
            & (dt > 0)
            & (dt <= 320)
            & (v == y[j])
            & (s >= 0)
            & (s < 10)
            & (s // 5 == k[j] // 5)
            & (s != k[j])
        )
        assert ok.sum() <= 1
        if ok.any() and eligible[j, s[ok].item()]:
            second[j] = s[ok].item()
    event = second < 10
    g, b = np.where(eligible[u])
    r = u[g]
    a = i[g]
    count = np.bincount(r, minlength=n)
    assert count.max() <= 16
    idx = np.arange(len(r)) - (np.cumsum(count) - count)[r]
    target = np.full(n, 16)
    positive = (y[r] == a) & (second[r] == b)
    target[r[positive]] = idx[positive]
    np.testing.assert_array_equal(target < 16, event)
    print(
        "trigger chains, distinct, feasible",
        event.sum(),
        len(set(zip(d.kill_row[event], t[event] + delay[event], k[event], strict=True))),
        (count > 0).sum(),
        flush=True,
    )
    wall, fog = rays(d, now, (t - d.round_start.to_numpy()) / 64)
    clear = wall & ~fog & (now[:, :, 14, None] < 0.1)
    aim = clear * np.exp(-degrees(now) / 16)

    def link(h):
        def near(j):
            return np.exp(-np.linalg.norm(now[r, h, :3] - now[r, j, :3], axis=1) / 600)

        return np.c_[near(a), near(k[r]), clear[r, h, a], clear[r, a, h], aim[r, h, a], aim[r, a, h]]

    wrong = rotate(eligible)[r, b]
    base = np.c_[designs["paths"][g], eligible.sum(1)[r], now[r, b, 5] / 100, now[r, b, 7] / 5000]
    z = np.c_[base, link(b)]
    swap = np.c_[base, link(wrong)]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    mass = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(mass), size=(3000, len(mass)))
    obs = y[u] == i
    assert obs.sum() == (y < 10).sum()
    if winner is not None:
        return winner(d, k, now, u, i, g, b, z, designs["paths"], y, second, ids, sample)
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        first = joint(designs["paths"], u, i, y, series, fold)

        def stage(mat, fold=fold, first=first):
            conditional = joint(mat, g, b, second[u], series[u], fold[u], sample_weight=obs.astype(float))
            p = np.zeros((n, 17))
            p[r, idx] = first[r, a] * conditional[g, b]
            p[:, 16] = 1 - p.sum(1)
            return p

        # Hypothetical first responders other than the observed one get zero training weight.
        models = dict(direct=joint(z, r, idx, target, series, fold, slots=16), staged=stage(z), swap=stage(swap))
        if extension is not None:
            extension(rows, split, fold, models, ids, sample, r, idx, a, b, target, delay)
            continue
        for name, p in models.items():
            np.testing.assert_allclose(p.sum(1), 1)
            assert (p >= 0).all()
            loss = -np.log(p[row, target])
            if name == "direct":
                ref = loss
            diff = loss - ref
            sums = np.bincount(ids, weights=diff)
            low, high = np.quantile(sums[sample].sum(1) / mass[sample].sum(1), [0.025, 0.975])
            pick = p[:, :16].argmax(1)
            prob = p[row, pick]
            for volume in (0.05, 0.1, 0.2):
                calls = []
                for f in np.unique(fold):
                    pool = row[fold == f]
                    calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * volume)]])
                c = np.asarray(calls)
                assert (prob[c] > 0).all()
                good = pick[c] == target[c]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        volume=volume,
                        n=n,
                        events=event.sum(),
                        loss=loss.mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                        brier=np.mean((1 - p[:, 16] - event) ** 2),
                        calls=len(c),
                        expected=prob[c].sum(),
                        correct=good.sum(),
                        half=(good & (delay[c] >= 32)).sum(),
                        wrong=(~good & event[c]).sum(),
                        none=(~event[c]).sum(),
                    )
                )
    if extension is not None:
        return rows
    df = pd.DataFrame(rows)
    print(df.query("volume==.1").to_string(index=False))
    df.to_csv(OUT / "worldreturnchain16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=study)

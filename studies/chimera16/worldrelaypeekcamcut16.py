"""Forecast sampled opponent exposure before the first fresh damage in 500 ms."""

import numpy as np
import pandas as pd
from worldrelaypeekpairalert16 import OUT, cues, inputs, labels, logistic, threshold
from worldrelaypeekpressure16 import clocks


def dataset(*, details=False):
    d, _, s, teams, pair, _, features, i, j = inputs()
    n = len(d)
    r = np.arange(n)[:, None]
    stamp, _, _ = labels(d, i, j)
    lookup = np.full((n, 10, 10), -1)
    lookup[r, i, j] = np.arange(40)
    rev = lookup[r, j, i]
    assert (rev >= 0).all()
    bank = cues(d, i, j, features["access"])
    fresh = bank["full"][:, :40, -6:-4].sum(2) == 0
    first = np.where(fresh, np.minimum(stamp, stamp[r, rev]), 999)
    clock = first.min(1)
    pair_hit = (first == clock[:, None]) & (clock[:, None] <= 32)
    slots = np.where(np.arange(10) != d.v.to_numpy()[:, None])[1].reshape(n, 9)
    membership = i[:, None, :] == slots[:, :, None]
    _, ready, _ = clocks(d, i, j)

    def participants(edges):
        return (membership & edges[:, None, :]).any(2)

    involved = participants(pair_hit)
    last = (np.minimum(clock, 32) - 1) // 8

    def view(samples, delay):
        ok = pair_hit & (last[:, None] >= samples - 1 + delay)
        for k in range(samples):
            ok &= ready[r, np.arange(40), np.maximum(last[:, None] - k, 0)]
        return participants(ok)

    truth = view(2, 0)
    delayed = view(2, 1)
    stable = view(3, 0)
    assert (stable <= delayed).all() and (delayed <= truth).all()
    hold = slots == d.k.to_numpy()[:, None]
    assert (hold.sum(1) == 1).all()

    def design(key):
        x = bank[key][:, :40]
        selected = membership & fresh[:, None, :]
        avg = np.einsum("npe,nef->npf", selected, x) / selected.sum(2, keepdims=True).clip(min=1)
        best = np.stack([np.where(selected[:, k, :, None], x, 0).max(1) for k in range(9)], 1)
        return np.concatenate(
            [
                np.ones_like(avg[:, :, :1]),
                avg[:, :, 1:],
                best[:, :, [4, 5, 6, 7, 8, 9, 10, 17, 18, 19, 20]],
                participants(fresh & ready[:, :, 0])[:, :, None],
            ],
            2,
        )

    if details:
        return (
            d,
            s,
            teams,
            pair,
            design("full"),
            truth,
            delayed,
            hold,
            i,
            j,
            stamp,
            ready,
            membership,
            bank["full"][:, :40],
            rev,
        )
    x = design("full")
    swap = design("swap")
    return d, s, teams, pair, x, swap, truth, delayed, stable, involved, hold, clock, i, j, stamp


def main():
    d, s, teams, pair, x, swap, truth, delayed, stable, involved, hold, clock, _, _, _ = dataset()
    n = len(d)
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        models = {"participant": (x, involved), "view": (x, truth), "swap": (swap, truth)}
        probs = {key: np.zeros_like(truth, float) for key in models}
        alerts = {key: np.zeros(n, bool) for key in models}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            keep = te | tr
            train, test = tr[keep], te[keep]
            ids = s[keep]
            masks = [(train, test)]
            for k in np.unique(ids[train] % 3):
                masks.append((train & (ids % 3 != k), train & (ids % 3 == k)))
            assert all(a.any() and not np.isin(ids[a], ids[b]).any() for a, b in masks)
            for key, (z, y) in models.items():
                pred = logistic(z[keep], y[keep], masks)
                probs[key][te] = pred[test]
                correct = truth[tr][np.arange(tr.sum()), pred[train].argmax(1)]
                cutoff = threshold(pred[train].max(1), correct, 3)
                alerts[key][te] = pred[test].max(1) > cutoff
        for key, p in probs.items():
            pick = p.argmax(1)
            a = np.arange(n)
            win = truth[a, pick]
            kept = (hold & truth).any(1)
            for mode, active in [("all", np.ones(n, bool)), ("alert", alerts[key])]:
                good = active & win
                diff = good.astype(int) - (active & kept).astype(int)
                boot = np.bincount(s, weights=diff)[draws].sum(1)
                calls.append(
                    dict(
                        split=name,
                        model=key,
                        mode=mode,
                        calls=active.sum(),
                        switches=sum(active & ~hold[a, pick]),
                        correct=good.sum(),
                        hold=sum(active & kept),
                        gained=sum(good & ~kept),
                        lost=sum(active & kept & ~win),
                        net_low=np.quantile(boot, 0.025),
                        net_high=np.quantile(boot, 0.975),
                        false=sum(active & ~win),
                        participant=sum(active & involved[a, pick]),
                        coverage=good.sum() / truth.any(1).sum(),
                        delayed=sum(active & delayed[a, pick]),
                        stable=sum(active & stable[a, pick]),
                        median_ms=np.median(clock[good]) * 1000 / 64 if good.any() else np.nan,
                    )
                )
            if key != "participant":
                rows.append(
                    dict(
                        split=name,
                        model=key,
                        n=n,
                        first=involved.any(1).sum(),
                        qualifying=truth.any(1).sum(),
                        delayed=delayed.any(1).sum(),
                        stable=stable.any(1).sum(),
                        expected=p.sum(),
                        events=truth.sum(),
                        brier=((p - truth) ** 2).mean(),
                        logloss=np.where(truth, -np.log(p), -np.log1p(-p)).mean(),
                        alert_prob=p.max(1)[alerts[key]].mean(),
                    )
                )
    for key, data in [("scores", rows), ("calls", calls)]:
        table = pd.DataFrame(data)
        print(table.to_string(index=False))
        table.to_csv(OUT / f"worldrelaypeekcamcut16_{key}.csv", index=False)


if __name__ == "__main__":
    main()

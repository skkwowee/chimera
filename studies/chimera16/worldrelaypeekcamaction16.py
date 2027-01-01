"""Audit cuts against earliest damage and earliest gun kill including ongoing fights."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcamcut16 import OUT, dataset, logistic


def main():
    d, s, teams, pair, x, truth, delayed, hold, i, j, stamp, ready, membership, edges, rev = dataset(details=True)
    n = len(d)
    r = np.arange(n)
    fresh = edges[:, :, -6:-4].sum(2) == 0
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    kill = np.full_like(stamp, 999)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, _ = log[lo:hi].T
        dt = t - row.tick
        valid = (
            (dt > 0)
            & (dt <= 32)
            & (kind == 1)
            & (gun == 1)
            & (a >= 0)
            & (a < 10)
            & (b >= 0)
            & (b < 10)
            & (a // 5 != b // 5)
        )
        for k in np.where(valid)[0]:
            mask = (i[u] == a[k]) & (j[u] == b[k])
            assert mask.sum() == 1
            kill[u, mask] = dt[k]

    def score(times, samples=2, delay=1):
        clock = times.min(1)
        events = (times == clock[:, None]) & (clock[:, None] <= 32)
        events = events | events[r[:, None], rev]
        last = (np.minimum(clock, 32) - 1) // 8
        open_view = events & (last[:, None] >= samples - 1)
        for k in range(samples):
            open_view &= ready[r[:, None], np.arange(40), np.maximum(0, last[:, None] - k)]
        now = (membership & open_view[:, None, :]).any(2)
        return now, now & (last[:, None] >= max(0, samples - 1) + delay), clock, (events & ~fresh).any(1)

    outcomes = {"damage": score(stamp), "kill": score(kill)}
    sensitivity = {
        (task, samples, delay): score(times, samples, delay)
        for task, times in [("damage", stamp), ("kill", kill)]
        for samples in [0, 2, 3]
        for delay in [0, 1, 2]
    }
    fresh_times = np.where(fresh, stamp, 999)
    hold_now, cut_later, _, _ = score(fresh_times)
    np.testing.assert_array_equal(hold_now, truth)
    np.testing.assert_array_equal(cut_later, delayed)
    slow = score(fresh_times, 2, 2)[1]
    assert (slow <= delayed).all() and slow.any()
    latency = []
    opener_edges = (i == d.k.to_numpy()[:, None]) | (j == d.k.to_numpy()[:, None])
    opener_now, opener_later, _, _ = score(np.where(opener_edges, kill, 999))
    opener_duel = ((kill <= 32) & ((i == d.k.to_numpy()[:, None]) | (j == d.k.to_numpy()[:, None]))).any(1)
    z = np.concatenate(
        [
            x,
            np.einsum("npe,nef->npf", membership, edges) / membership.sum(2, keepdims=True),
            (membership & ready[:, None, :, 0]).any(2)[:, :, None],
        ],
        2,
    )
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekcamgain16_scores.csv")
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        policies = ["fresh", "damage", "kill", "both", "slow"]
        picks = {key: np.full(n, -1) for key in policies}
        switch = {(key, b): np.zeros(n, bool) for key in policies for b in [3, 5]}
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
            margins = {}
            for key in policies:
                if key == "slow":
                    margin = logistic(x[keep], slow[keep], masks) - margins["fresh_hold"]
                elif key == "both":
                    margin = margins["damage"] + margins["kill"]
                else:
                    features, now, later = (x, truth, delayed) if key == "fresh" else (z, *outcomes[key][:2])
                    current = logistic(features[keep], now[keep], masks)
                    change = logistic(features[keep], later[keep], masks)
                    margin = change - current[hold[keep]][:, None]
                    if key == "fresh":
                        margins["fresh_hold"] = current[hold[keep]][:, None]
                margins[key] = margin
                margin = np.where(hold[keep], -np.inf, margin)
                picks[key][te] = margin[test].argmax(1)
                best = margin.max(1)
                for b in [3, 5]:
                    cap = int(train.sum() * b / 100)
                    cutoff = max(0, np.sort(best[train])[::-1][cap])
                    switch[key, b][te] = best[test] > cutoff
        for (key, b), active in switch.items():
            v = picks[key]
            assert (v >= 0).all() and not hold[r, v].any()
            if key == "fresh":
                check = old[(old.split == name) & (old.model == "delay") & (old.budget == b)].iloc[0]
                assert active.sum() == check.switches and sum(active & opener_duel) == check.opener_kill_or_death
                assert np.where(active, delayed[r, v], truth[hold]).sum() == check.total
            if key in ["fresh", "slow"] and b == 5:
                for (task, samples, delay), (now, later, _clock, _) in sensitivity.items():
                    kept = now[hold]
                    win = later[r, v]
                    gain = active & win & ~kept
                    lost = active & ~win & kept
                    net = gain.astype(int) - lost.astype(int)
                    boot = 100 * np.bincount(s, weights=net)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    if samples == 3 and delay == 2:
                        assert not later.any()
                    latency.append(
                        dict(
                            split=name,
                            model=key,
                            task=task,
                            samples=samples,
                            delay_ms=125 * delay,
                            switches=active.sum(),
                            possible=(kept | later.any(1)).sum(),
                            held=kept.sum(),
                            gained=gain.sum(),
                            lost=lost.sum(),
                            total=kept.sum() + net.sum(),
                            net100=100 * net.mean(),
                            low=np.quantile(boot, 0.025),
                            high=np.quantile(boot, 0.975),
                        )
                    )
            if key == "slow":
                continue
            for task, (now, later, clock, ongoing) in outcomes.items():
                kept = now[hold]
                win = later[r, v]
                gain = active & win & ~kept
                lost = active & ~win & kept
                net = gain.astype(int) - lost.astype(int)
                boot = 100 * np.bincount(s, weights=net)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        model=key,
                        budget=b,
                        task=task,
                        switches=sum(active),
                        events=sum(clock <= 32),
                        possible=sum(kept | later.any(1)),
                        held=sum(kept),
                        total=sum(kept) + net.sum(),
                        gained=sum(gain),
                        lost=sum(lost),
                        continuing_gain=sum(gain & ongoing),
                        continuing_loss=sum(lost & ongoing),
                        opener_duels=sum(active & opener_duel),
                        opener_duel_loss=sum(lost & opener_duel),
                        opener_hold_view=sum(active & opener_now[hold]),
                        opener_switch_view=sum(active & opener_later[r, v]),
                        opener_specific_loss=sum(active & opener_now[hold] & ~opener_later[r, v]),
                        net100=100 * net.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                    )
                )
    results = pd.DataFrame(rows)
    pd.DataFrame(latency).to_csv(OUT / "worldrelaypeekcamlatency16_scores.csv", index=False)
    results.to_csv(OUT / "worldrelaypeekcamaction16_scores.csv", index=False)


if __name__ == "__main__":
    main()

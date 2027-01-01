"""Only cut from the opening killer when estimated view improvement clears a margin."""

import numpy as np
import pandas as pd
from worldrelaypeekcamcut16 import OUT, dataset, logistic


def main():
    d, s, teams, pair, x, swap, truth, delayed, _, _, hold, clock, i, j, stamp = dataset()
    n = len(d)
    r = np.arange(n)
    opener = d.k.to_numpy()
    kept = (truth & hold).any(1)
    assert kept.sum() == 65
    contact = ((stamp <= 32) & ((i == opener[:, None]) | (j == opener[:, None]))).any(1)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    duel = np.zeros(n, bool)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, _ = log[lo:hi].T
        duel[u] = np.any(
            (t > row.tick)
            & (t <= row.tick + 32)
            & (kind == 1)
            & (gun == 1)
            & ((a == row.k) | (b == row.k))
            & (a >= 0)
            & (a < 10)
            & (b >= 0)
            & (b < 10)
            & (a // 5 != b // 5)
        )
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        for_model = ["immediate", "delay", "guard", "swap"]
        picks = {key: np.full(n, -1) for key in for_model}
        switch = {(key, b): np.zeros(n, bool) for key in for_model for b in [1, 3, 5, 100]}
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
            now = logistic(x[keep], truth[keep], masks)
            later = logistic(x[keep], delayed[keep], masks)
            cost = logistic(x[hold][keep, None, :], duel[keep, None], masks)
            swapped = logistic(swap[keep], delayed[keep], masks)
            for key, p in zip(for_model, [now, later, later - cost, swapped], strict=True):
                margin = np.where(hold[keep], -np.inf, p - now[hold[keep]][:, None])
                picks[key][te] = margin[test].argmax(1)
                best = margin.max(1)
                for b in [1, 3, 5, 100]:
                    cap = int(train.sum() * b / 100)
                    cutoff = max(0, np.sort(best[train])[::-1][cap]) if cap < train.sum() else 0
                    assert sum(best[train] > cutoff) <= cap
                    switch[key, b][te] = best[test] > cutoff
        for (key, b), active in switch.items():
            v = picks[key]
            assert (v >= 0).all() and not hold[r, v].any()
            win = delayed[r, v]
            gain = active & win & ~kept
            lost = active & ~win & kept
            net = gain.astype(int) - lost.astype(int)
            boot = 100 * np.bincount(s, weights=net)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    model=key,
                    budget=b,
                    openings=n,
                    switches=active.sum(),
                    switched_views=(win & active).sum(),
                    hold=kept.sum(),
                    total=kept.sum() + net.sum(),
                    gained=gain.sum(),
                    lost=lost.sum(),
                    net100=100 * net.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    delay_loss=sum(active & truth[r, v] & ~win),
                    opener_damage=sum(active & contact),
                    opener_kill_or_death=sum(active & duel),
                    no_view_opener_duel=sum(active & duel & ~win),
                    median_gain_ms=np.median(clock[gain]) * 1000 / 64 if gain.any() else np.nan,
                )
            )
    results = pd.DataFrame(rows)
    print(results.query("budget==3 or (split=='series' and model=='delay')").to_string(index=False))
    results.to_csv(OUT / "worldrelaypeekcamgain16_scores.csv", index=False)


if __name__ == "__main__":
    main()

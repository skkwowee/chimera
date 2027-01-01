"""Name one participant in the globally next fresh exchange at 500–1000 ms."""

import numpy as np
import pandas as pd
from worldrelaypeekpairalert16 import OUT, conditional, cues, inputs, labels, logistic, summarize, threshold


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, _, _ = labels(d, i, j)
    lookup = np.full((len(d), 10, 10), -1)
    lookup[r, i, j] = np.arange(40)
    rev = lookup[r, j, i]
    assert (rev >= 0).all()
    x = cues(d, i, j, features["access"])["full"][:, :40]
    fresh = x[:, :, -6:-4].sum(2) == 0
    first = np.where(fresh, np.minimum(stamp, stamp[r, rev]), 999)
    clock = first.min(1)
    early = clock < 32
    late = (clock >= 32) & (clock <= 64)
    next_pair = (first == clock[:, None]) & late[:, None]
    live = np.arange(10) != d.v.to_numpy()[:, None]
    slots = np.where(live)[1].reshape(len(d), 9)
    membership = i[:, None, :] == slots[:, :, None]
    assert (membership.sum(1) == 1).all()
    truth = (membership & next_pair[:, None, :]).any(2)
    assert (truth.any(1) == late).all() and (truth[late].sum(1) >= 2).all()
    print(
        "early, late, absent, multiple pairs", early.sum(), late.sum(), (clock > 64).sum(), (next_pair.sum(1) > 2).sum()
    )

    def pool(edges):
        return np.einsum("npe,nef->npf", membership, edges)

    candidates = membership & fresh[:, None, :]
    count = candidates.sum(2)
    avg = pool(x * fresh[:, :, None]) / np.maximum(count[:, :, None], 1)
    maximum = np.zeros_like(avg)
    for k in range(9):
        maximum[:, k] = np.where(candidates[:, k, :, None], x, 0).max(1)
    player = np.concatenate(
        [
            np.ones_like(avg[:, :, :1]),
            avg[:, :, 1:],
            maximum[:, :, [4, 5, 6, 7, 8, 9, 10, 17, 18, 19, 20]],
            count[:, :, None] / 5,
        ],
        2,
    )
    context = np.concatenate(
        [np.ones((len(d), 1)), x.max(1)[:, [4, 5, 7, 9, 17, 19, -8, -4]], x.mean(1)[:, [4, 5, 7, 9, 17, 19, -8, -4]]], 1
    )[:, None, :]
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        probs = {key: np.zeros_like(truth, dtype=float) for key in ["player", "timing", "pair_sum"]}
        fired = {(key, b): np.zeros(len(s), bool) for key in probs for b in [1, 3, 5]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            keep = te | tr
            train = tr[keep]
            test = te[keep]
            ids = s[keep]
            masks = [(train, test)]
            for k in np.unique(ids[train] % 3):
                masks.append((train & (ids % 3 != k), train & (ids % 3 == k)))
            assert all(a.any() and not np.isin(ids[a], ids[b]).any() for a, b in masks)
            assert np.all(sum(b.astype(int) for _, b in masks) == 1)
            direct = logistic(player[keep], truth[keep], masks)
            survive = 1 - logistic(context[keep], early[keep, None], masks)
            timing = survive * conditional(
                player[keep], truth[keep], masks, np.broadcast_to(~early[keep, None], direct.shape)
            )
            edge = conditional(
                x[keep], next_pair[keep], masks, np.broadcast_to(~early[keep, None], next_pair[keep].shape)
            )
            edge = (edge + edge[np.arange(len(edge))[:, None], rev[keep]]) / 2
            total = np.einsum("npe,ne->np", membership[keep], edge * fresh[keep])
            summed = survive * np.minimum(total, 1)
            for key, p in [("player", direct), ("timing", timing), ("pair_sum", summed)]:
                p = np.where(count[keep] > 0, p, 0)
                probs[key][te] = p[test]
                score = p[train].max(1)
                correct = truth[tr][np.arange(tr.sum()), p[train].argmax(1)]
                for b in [1, 3, 5]:
                    cutoff = threshold(score, correct, b)
                    fired[key, b][te] = p[test].max(1) > cutoff
        for key, p in probs.items():
            loss = np.where(truth, -np.log(p.clip(min=1e-15)), -np.log1p(-p))
            if key == "player":
                ref = loss
            change = (loss - ref).mean(1)
            boot = np.bincount(s, weights=change)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    model=key,
                    n=truth.size,
                    events=truth.sum(),
                    expected=p.sum(),
                    brier=((p - truth) ** 2).mean(),
                    logloss=loss.mean(),
                    delta=change.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                )
            )
            for b in [1, 3, 5]:
                active = fired[key, b]
                out = summarize(s, draws, p, truth, np.broadcast_to(clock[:, None], truth.shape), active)
                out["wrong_player"] = out["false"] - out["early"] - out["absent"]
                calls.append(dict(split=name, model=key, budget=b, **out))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(calls).query("budget==3").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeekplayeralert16_scores.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "worldrelaypeekplayeralert16_calls.csv", index=False)


if __name__ == "__main__":
    main()

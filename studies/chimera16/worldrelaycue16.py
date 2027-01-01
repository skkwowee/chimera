"""Matched history ablations for the 500 ms opening race. Development only."""

import numpy as np
import pandas as pd
from worldrelayimpact16 import OUT, data, train


def run():
    d, state, real, wrong, code, lead = data()
    n = len(d)
    y = d.win.to_numpy(copy=True)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    den = boot(np.ones(n))

    def interval(v):
        return np.quantile(boot(v) / den, [0.025, 0.975])

    names = ["current", "movement", "turn", "gun", "step", "emissions", "all"]
    flags = np.repeat(
        [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]],
        [5, 4, 1, 1],
        axis=1,
    )
    features = np.stack([np.c_[state, h * mask] for h in [real, wrong] for mask in flags])
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            assert not np.isin(s[tr], s[te]).any()
            splits.append((tr, te))
        pred = np.full((len(features), n, 5), np.nan)
        for start in range(0, len(splits), 5):
            folds = splits[start : start + 5]
            avg = np.mean([train(features, code, y, np.ones(n), folds, seed) for seed in range(1601, 1606)], axis=0)
            for i, (_, test) in enumerate(folds):
                pred[:, test] = avg[:, i, test]
        np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-6)
        np.testing.assert_allclose(pred[0], pred[len(names)], atol=1e-5)
        losses = ((pred[:, :, 1:] - np.eye(4)[code]) ** 2).sum(2)
        for j, name in enumerate(names):
            p = pred[j]
            diff = losses[j] - losses[0]
            swap = losses[j] - losses[j + len(names)]
            lo, hi = interval(diff)
            a, b = interval(swap)
            directional = np.c_[p[:, 2], p[:, 3:].sum(1)]
            call = directional.max(1) >= 0.25
            right = call & (code > 0) & (directional.argmax(1) == (code >= 2))
            rows.append(
                dict(
                    split=split,
                    model=name,
                    n=n,
                    race=losses[j].mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    vs_swap=swap.mean(),
                    swap_low=a,
                    swap_high=b,
                    win=((p[:, 0] - y) ** 2).mean(),
                    calls=sum(call),
                    expected=directional[call].max(1).sum(),
                    hits=sum(right),
                    late=sum(right & (lead >= 16)),
                    false20=20 * sum(call & ~right) / n,
                    lead=np.median(lead[right]),
                )
            )
        print(pd.DataFrame(rows[-len(names) :]).to_string(index=False), flush=True)
    out = pd.DataFrame(rows)
    previous = pd.read_csv(OUT / "worldrelayimpact16_scores.csv")
    for name, old in [("current", "current"), ("all", "actual")]:
        ref = previous[(previous.history == old) & (previous["head"] == "auxiliary")]
        np.testing.assert_allclose(out[out.model == name].race, ref.race, atol=1e-5)
    out.to_csv(OUT / "worldrelaycue16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

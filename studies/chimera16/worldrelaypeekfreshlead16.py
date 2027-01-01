"""Separate recent exchanges from first pair damage with at least 500 ms lead."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcues16 import cues
from worldrelaypeekjointfocus16 import OUT, inputs, labels, logistic


def main():
    d, _, s, teams, pair, _, features, i, j = inputs()
    r = np.arange(len(d))[:, None]
    stamp, _, _ = labels(d, i, j)
    matrix = np.full((len(d), 10, 10), 999)
    matrix[r, i, j] = stamp
    reverse = matrix[r, j, i]
    hit = stamp <= 64
    bank, shot, _ = cues(d, i, j, features["access"], emit=True)
    prior = bank["full"][:, :40, -6:-4].sum(2) > 0
    assert prior.any(1).sum() == 180
    silent = (shot[r, i] == 0) & (shot[r, j] == 0)
    fresh = ~prior
    delayed = hit & (stamp >= 32) & (stamp < reverse)
    assert not (delayed & (reverse < 32)).any()
    s = np.unique(s, return_inverse=True)[1]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        for task, y in [("any", hit), ("delayed", delayed)]:
            for key in ["base", "damage", "full", "swap"]:
                p = logistic(bank[key][:, :40], y, masks)
                loss = np.where(y, -np.log(p), -np.log1p(-p))
                if key == "base":
                    ref = loss
                for group, mask in [("all", np.ones_like(hit)), ("fresh", fresh), ("silent", fresh & silent)]:
                    delta = ((loss - ref) * mask).sum(1)
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s, weights=mask.sum(1))[draws].sum(
                        1
                    )
                    rows.append(
                        dict(
                            split=name,
                            task=task,
                            model=key,
                            group=group,
                            n=mask.sum(),
                            events=y[mask].sum(),
                            positive_rounds=(y & mask).any(1).sum(),
                            logloss=loss[mask].mean(),
                            brier=((p - y) ** 2)[mask].mean(),
                            delta=delta.sum() / mask.sum(),
                            low=np.quantile(boot, 0.025),
                            high=np.quantile(boot, 0.975),
                        )
                    )
                    score = np.where(mask, p, -1)
                    u = np.argsort(-score.max(1))[:50]
                    v = score[u].argmax(1)
                    assert mask[u, v].all()
                    ok = y[u, v]
                    calls.append(
                        dict(
                            split=name,
                            task=task,
                            model=key,
                            group=group,
                            correct=ok.sum(),
                            false=50 - ok.sum(),
                            mean_prob=p[u, v].mean(),
                            coverage=ok.sum() / (y & mask).any(1).sum(),
                            median_ms=np.median(stamp[u, v][ok]) * 1000 / 64 if ok.any() else np.nan,
                            prior_damage=prior[u, v].sum(),
                            either_fired=(~silent[u, v]).sum(),
                            silent_hits=(silent[u, v] & fresh[u, v] & hit[u, v]).sum(),
                            early_hits=(stamp[u, v] < 32).sum(),
                            fresh_delayed=(fresh[u, v] & delayed[u, v]).sum(),
                            no_hit=(~hit[u, v]).sum(),
                        )
                    )
    scores = pd.DataFrame(rows)
    calls = pd.DataFrame(calls)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekpressurebody16_scores.csv")
    np.testing.assert_allclose(
        scores.query("task=='any' and model=='base' and group=='all'").logloss,
        old.query("model=='base'").logloss,
        atol=1e-10,
    )
    print(calls.query("split=='series' and model in ['base','full']").to_string(index=False))
    print(scores.query("group=='fresh' and model=='full'").to_string(index=False))
    scores.to_csv(OUT / "worldrelaypeekfreshlead16_scores.csv", index=False)
    calls.to_csv(OUT / "worldrelaypeekfreshlead16_calls.csv", index=False)


if __name__ == "__main__":
    main()

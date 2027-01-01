"""Who responds after opening death and does naming the opener help winner forecasts?"""

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
from worldrelaypeeklate16 import OUT, choice, damage, history, inputs, inventory, models, projections


def states(i, j, k, mode):
    opener_side = i // 5 == k[:, None] // 5
    role = np.where(opener_side, 1, 2)
    if mode == "event":
        role = np.ones_like(i)
    elif mode == "victim":
        role = np.where(j == k[:, None], 3, role)
    elif mode == "both":
        role = np.where(i == k[:, None], 4, np.where(j == k[:, None], 3, role))
    return np.eye(role.max() + 1)[np.pad(role, ((0, 0), (0, 1)))]


def marginal(mapping, hit, direct, win, s, masks):
    observed = mapping[np.arange(len(hit)), hit, 1:]
    _, beta = fit(np.c_[direct, observed], win, None, s, masks=masks, coefficients=True)
    width = direct.shape[1]
    logits = (direct * beta[:, :width]).sum(1)[:, None] + np.c_[np.zeros(len(hit)), beta[:, width:]]
    conditional = 1 / (1 + np.exp(-logits))
    return np.einsum("npc,nc->np", mapping, conditional)


def run():
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    n = len(d)
    k = d.k.to_numpy()
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = projections(d, i, j, burst["count"])
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
    scores = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        base = fit(direct, win, None, s, masks=masks)
        for end in [64, 128]:
            hit, lead, tied = damage(d, i, j, timing=True, horizon=end)
            predictions = {
                name: choice(designs[name], hit, np.ones(n), masks) for name in ["base", "path", "swap", "reverse"]
            }
            outcomes = {}
            for mode in ["event", "side", "victim", "both"]:
                mapping = states(i, j, k, mode)
                values = marginal(mapping, hit, direct, win, s, masks)
                outcomes[mode] = (predictions["path"] * values).sum(1)
            outcomes["direct"] = base
            outcomes["swap"] = (predictions["swap"] * values).sum(1)
            tasks = {
                "winner": (
                    win,
                    outcomes,
                    [
                        ("event", "direct"),
                        ("side", "direct"),
                        ("side", "event"),
                        ("victim", "side"),
                        ("both", "side"),
                        ("both", "direct"),
                        ("both", "swap"),
                    ],
                )
            }
            for task, mask in [
                ("reply", i // 5 != k[:, None] // 5),
                ("opener_hit", j == k[:, None]),
                ("opener_fires_hit", i == k[:, None]),
            ]:
                truth = np.pad(mask, ((0, 0), (0, 1)))[np.arange(n), hit]
                probs = {name: (p[:, :40] * mask).sum(1) for name, p in predictions.items()}
                tasks[task] = (truth, probs, [("path", key) for key in ["base", "swap", "reverse"]])
                for name, p in probs.items():
                    ids = np.argsort(-p, kind="stable")[:175]
                    ok = ids[truth[ids]]
                    calls.append(
                        dict(
                            split=split,
                            end=end,
                            task=task,
                            model=name,
                            events=truth.sum(),
                            hits=len(ok),
                            false=175 - len(ok),
                            precision=len(ok) / 175,
                            recall=len(ok) / truth.sum(),
                            mean_prob=p[ids].mean(),
                            median_ms=np.median(lead[ok]) * 1000 / 64,
                            timely=sum(lead[ok] >= 32),
                        )
                    )
            for task, (truth, probs, comparisons) in tasks.items():
                for model, ref in comparisons:
                    err = (probs[model] - truth) ** 2
                    old = (probs[ref] - truth) ** 2
                    delta = err - old
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
                    low, high = np.quantile(boot, [0.025, 0.975])
                    scores.append(
                        dict(
                            split=split,
                            end=end,
                            task=task,
                            model=model,
                            ref=ref,
                            n=n,
                            ties=sum(tied),
                            brier=err.mean(),
                            baseline=old.mean(),
                            delta=delta.mean(),
                            low=low,
                            high=high,
                        )
                    )
    for label, df in [("calls", pd.DataFrame(calls)), ("scores", pd.DataFrame(scores))]:
        assert np.isfinite(df.select_dtypes("number")).all().all()
        print(df.query("split=='series' and end==64").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeekrole16_{label}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

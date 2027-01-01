"""Unconditional first-pair forecasts with 250–500 ms lead after opening death."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekpath16 import OUT, damage, projections
from worldrelaypeekstop16 import choice, history, inputs, inventory, models


def compete(z, hit, lead, late, masks, start=16):
    early = (lead > 0) & (lead < start)
    # Extra early class captures simultaneous or unmatched damage before the forecast window.
    first = np.where(early, np.where(hit == 40, 41, hit), 40)
    x = np.insert(z, z.shape[2] - 2, 0, axis=2)
    extra = x[:, 40:41].copy()
    extra[:, :, -3] = 1
    x = np.concatenate([x, extra], axis=1)
    survival = choice(x, first, np.ones(len(hit)), masks)[:, 40]
    after = choice(z, late, np.ones(len(hit)), [(tr & ~early, te) for tr, te in masks])
    return survival[:, None] * after[:, :40]


def run():
    d, _, s, teams, pair, _, features, i, j, _ = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = projections(d, i, j, burst["count"])
    hit, lead, tied = damage(d, i, j, timing=True)
    late = np.where(lead >= 16, hit, 40)
    print(
        "unique early, unique late, ties, unmatched, none",
        sum((hit < 40) & (lead < 16)),
        sum(late < 40),
        sum(tied),
        sum((hit == 40) & (lead > 0) & ~tied),
        sum(lead == 0),
    )
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekpath16_scores.csv")
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    denom = np.bincount(s)[draws].sum(1)
    scores = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        fraction = np.zeros(n)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
            fraction[te] = sum(late[tr] < 40) / sum(hit[tr] < 40)
        z = designs["path"]
        anyhit = choice(z, hit, np.ones(n), masks)
        ref = prior.query("split==@split and label=='hit' and task=='joint' and model=='path' and ref=='end'").iloc[0]
        np.testing.assert_allclose(((anyhit - np.eye(41)[hit]) ** 2).sum(1).mean(), ref.brier, atol=1e-7)
        predictions = dict(scaled=anyhit[:, :40] * fraction[:, None], direct=choice(z, late, np.ones(n), masks)[:, :40])
        for key in ["path", "base", "swap", "reverse"]:
            predictions[key] = compete(designs[key], hit, lead, late, masks)
        losses = {}
        for name, p in predictions.items():
            full = np.c_[p, 1 - p.sum(1)]
            assert np.isfinite(full).all() and full.min() >= -1e-9
            losses[name] = ((full - np.eye(41)[late]) ** 2).sum(1)
            picked = p.argmax(1)
            prob = p.max(1)
            for budget in [50, 175]:
                # Preserve the original untimed ranking for the scaled control.
                rank = anyhit[:, :40].max(1) if name == "scaled" else prob
                ids = np.argsort(-rank, kind="stable")[:budget]
                ok = ids[picked[ids] == late[ids]]
                early = ids[(lead[ids] > 0) & (lead[ids] < 16) & (hit[ids] < 40)]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        budget=budget,
                        timely=len(ok),
                        early_same=sum(picked[early] == hit[early]),
                        wrong=sum((hit[ids] < 40) & (picked[ids] != hit[ids])),
                        none=sum(lead[ids] == 0),
                        ties=sum(tied[ids]),
                        unmatched=sum((hit[ids] == 40) & (lead[ids] > 0) & ~tied[ids]),
                        precision=len(ok) / budget,
                        recall=len(ok) / sum(late < 40),
                        mean_prob=prob[ids].mean(),
                        median_ms=np.median(lead[ok]) * 1000 / 64,
                    )
                )
        for model, ref in [
            ("direct", "scaled"),
            ("path", "scaled"),
            ("path", "direct"),
            ("path", "base"),
            ("path", "swap"),
            ("path", "reverse"),
        ]:
            delta = losses[model] - losses[ref]
            boot = np.bincount(s, weights=delta)[draws].sum(1) / denom
            low, high = np.quantile(boot, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    model=model,
                    ref=ref,
                    n=n,
                    late=sum(late < 40),
                    brier=losses[model].mean(),
                    baseline=losses[ref].mean(),
                    delta=delta.mean(),
                    low=low,
                    high=high,
                )
            )
    table = pd.DataFrame(calls)
    assert (table[["timely", "early_same", "wrong", "none", "ties", "unmatched"]].sum(axis=1) == table.budget).all()
    for key, df in [("calls", table), ("scores", pd.DataFrame(scores))]:
        print(df.query("split=='series'").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeeklate16_{key}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()

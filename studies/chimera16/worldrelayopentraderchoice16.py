"""Shared multinomial first-hit choice with no unique pair as reference."""

import numpy as np
import pandas as pd
import torch
from worldrelayopentraderfirsthit16 import OUT, logistic, sample


def choice(z, first, masks):
    x = torch.as_tensor(z, device="cuda", dtype=torch.float64)
    y = torch.as_tensor(first, device="cuda", dtype=x.dtype)
    reg = 2 * torch.eye(x.shape[-1], device="cuda", dtype=x.dtype)
    reg[0, 0] = 0
    out = np.zeros((len(z), 41))
    for tr, te in masks:
        a = x[tr]
        beta = reg[:, 0].clone()
        beta[0] = -5

        def probs(features, beta=beta):
            scores = features @ beta
            return torch.nn.functional.pad(scores, (0, 1)).softmax(1)

        target = y[tr]
        flat = a.flatten(0, 1)
        for _ in range(60):
            p = probs(a)[:, :40]
            grad = flat.T @ (p - target).flatten() + reg @ beta
            mean = (a * p[:, :, None]).sum(1)
            h = flat.T @ (flat * p.reshape(-1, 1)) - mean.T @ mean + reg
            step = torch.linalg.solve(h, grad)
            beta -= step / step.abs().max().clamp(min=1)
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        out[te] = probs(x[te]).cpu().numpy()
    return out


def main():
    d, _, _, edge, first, other, lag, aim = sample()
    n = len(d)
    unique = first.any(1)
    truth = np.c_[first, ~unique]
    assert (truth.sum(1) == 1).all()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        z = edge["aligned"]
        raw = logistic(z, first, masks)
        odds = np.c_[raw / (1 - raw), np.ones(n)]
        raw_extra = logistic(np.dstack([z, aim, np.roll(aim, 20, axis=1)]), first, masks)
        extra = np.c_[raw_extra / (1 - raw_extra), np.ones(n)]
        models = dict(
            binary=odds / odds.sum(1, keepdims=True),
            binary_extra=extra / extra.sum(1, keepdims=True),
            joint=choice(z, first, masks),
            unrestricted=choice(np.dstack([z, aim, np.roll(aim, 20, axis=1)]), first, masks),
        )
        losses = {}
        for key, p in models.items():
            np.testing.assert_allclose(p.sum(1), 1)
            assert (p > 0).all()
            loss = -np.log(p[truth])
            losses[key] = loss
            boot = np.bincount(s, loss - losses["binary"])[draws].sum(1) / np.bincount(s)[draws].sum(1)
            mass = 1 - p[:, -1]
            occ = -np.log(np.where(unique, mass, 1 - mass))
            for scope, use in [("all", np.ones_like(first)), ("other", other)]:
                pairscore = p[:, :40] * use
                top = np.argsort(-pairscore.max(1))[:100]
                hits = top[first[top, pairscore.argmax(1)[top]]]
                rows.append(
                    dict(
                        split=name,
                        model=key,
                        scope=scope,
                        logloss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        occurrence=occ.mean(),
                        identity=(loss - occ).sum() / unique.sum(),
                        brier=((p - truth) ** 2).sum(1).mean(),
                        correct=len(hits),
                        forecast=pairscore.max(1)[top].mean(),
                        coverage=len(hits) / (first & use).sum(),
                        median_ms=np.median(lag[hits]) * 1000 / 64,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderchoice16_scores.csv", index=False)


if __name__ == "__main__":
    main()

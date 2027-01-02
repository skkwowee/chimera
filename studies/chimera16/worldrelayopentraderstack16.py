"""Series-cross-fitted next-death probabilities for development winner forecasts."""

import numpy as np
import pandas as pd
import torch
from worldrelayopentraderrace16 import OUT, inputs, logistic


def crossfit(features, outcome, s, tr):
    # Three inner fits predict outer training rows. The fourth predicts outer test rows.
    bins = s % 3
    groups = np.where(tr, bins, 3)
    masks = np.stack([tr & (groups != j) for j in range(4)])
    assert masks.sum(1).min() > 0
    for j, mask in enumerate(masks):
        assert not np.intersect1d(s[mask], s[groups == j]).size
    x = torch.as_tensor(features[:, 1:], device="cuda", dtype=torch.float32)
    w = torch.as_tensor(masks, device="cuda", dtype=x.dtype)
    w = w / w.sum(1, keepdim=True)
    centered = x[None] - (w @ x)[:, None]
    std = (centered.square() * w[:, :, None]).sum(1).sqrt().clamp_min(0.05)
    z = (centered / std[:, None]).clamp(-5, 5)
    target = torch.nn.functional.one_hot(torch.as_tensor(outcome, device="cuda"), 7).float()
    # Full-batch ridge multinomial regression, no winner labels.
    beta = torch.zeros((4, z.shape[2], 7), device="cuda", requires_grad=True)
    bias = torch.log((w @ target).clamp_min(0.001))[:, None].detach().requires_grad_()
    opt = torch.optim.Adam([beta, bias], lr=0.04)
    for _ in range(80):
        logp = (z @ beta + bias).log_softmax(2)
        loss = -(logp * target[None] * w[:, :, None]).sum() + 0.02 * beta.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = (z @ beta + bias).softmax(2).cpu().numpy()[groups, np.arange(len(s))]
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    return p


def evaluate(horizon):
    d, side, state, direct, outcome = inputs(horizon)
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

        y = d.win.to_numpy() == side
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)
        preds = {key: np.zeros(len(y)) for key in ("state", "trade", "all", "balance", "pace")}
        event_loss = np.zeros(len(y))
        prior_loss = np.zeros(len(y))
        for tr, te in masks:
            p = crossfit(direct, outcome, s, tr)
            one = np.eye(7)[outcome]
            event_loss[te] = ((p[te] - one[te]) ** 2).sum(1)
            prior_loss[te] = ((one[tr].mean(0) - one[te]) ** 2).sum(1)
            plus = p[:, 1] + p[:, 4]
            minus = p[:, 2] + p[:, 3]
            for model, feat in dict(
                state=state,
                trade=np.c_[state, p[:, 1]],
                all=np.c_[state, p],
                balance=np.c_[state, plus - minus],
                pace=np.c_[state, plus - minus, plus + minus],
            ).items():
                preds[model][te] = logistic(feat[:, None, :], y[:, None], [(tr, np.ones_like(te))])[te, 0]
        losses = {}
        for model, p in preds.items():
            assert ((p > 0) & (p < 1)).all()
            loss = (p - y) ** 2
            losses[model] = loss
            ref = "state"
            boot = np.bincount(s, loss - losses[ref])[draws].sum(1) / np.bincount(s)[draws].sum(1)
            rows.append(
                dict(
                    ticks=horizon,
                    split=name,
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    logloss=-np.where(y, np.log(p), np.log1p(-p)).mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    forecast=p.mean(),
                    observed=y.mean(),
                    event_brier=event_loss.mean(),
                    prior_brier=prior_loss.mean(),
                )
            )
    return pd.DataFrame(rows)


def main():
    table = pd.concat([evaluate(h) for h in (64, 192)])
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderstack16_scores.csv", index=False)


if __name__ == "__main__":
    main()

"""Estimate trade incidence and conditional responder identity separately."""

import time

import numpy as np
import pandas as pd
import torch
from gapfresh16 import rotate
from worldpreaim16 import fit
from worldrelaytrade16 import OUT, data


def choose(features, m, event, truth, wt, folds, masks):
    def gpu(v):
        return torch.as_tensor(v, dtype=torch.float32, device="cuda")

    z = gpu(features)
    live = gpu(m)
    choices = np.full((len(masks), len(m), m.shape[1]), np.nan)
    for start in range(0, len(folds), 6):
        block = folds[start : start + 6]
        weights = gpu(np.stack([tr * event * wt for tr, _ in block]))[:, event]
        weights /= weights.sum(1, keepdim=True)
        beta = torch.nn.Parameter(torch.zeros((len(block), len(masks), features.shape[2]), device="cuda"))
        opt = torch.optim.Adam([beta], lr=0.12)
        ze = z[event].flatten(0, 1)
        labels = gpu(truth[event])
        for _ in range(70):
            co = (beta * gpu(masks)).flatten(0, 1)
            logits = (co @ ze.T).view(len(block), len(masks), -1, m.shape[1]).masked_fill(live[event] == 0, -1e6)
            loss = -(logits.log_softmax(-1) * labels).sum(-1)
            opt.zero_grad()
            ((weights[:, None] * loss).sum() + 0.002 * co.square().sum()).backward()
            opt.step()
            torch.cuda.synchronize()
            time.sleep(0.004)
        for h, (_, te) in enumerate(block):
            logits = ((beta[h] * gpu(masks)) @ z[te].flatten(0, 1).T).view(len(masks), -1, m.shape[1])
            choices[:, te] = logits.masked_fill(live[te] == 0, -1e6).softmax(-1).detach().cpu().numpy()
    np.testing.assert_allclose(choices.sum(2), 1, atol=1e-6)
    return choices


def main(evaluate=None):
    d, state, code, lead, who, response, m, x, i, j, aim, line, fire, step = data(actors=True)
    event = code == 1
    r = np.arange(len(d))
    assert np.array_equal(who >= 0, event) and m[r[event], who[event]].all()
    assert ((response[event] > lead[event]) & (response[event] <= lead[event] + 192)).all()

    def proximity(dst):
        return np.exp(-np.linalg.norm(x[:, :, :3] - x[r, dst, None, :3], axis=2) / 600)

    target = proximity(i)
    access = line[r, :, i]
    focus = aim[r, :, i]
    base = [target, proximity(j)]
    angles = [access, focus, access * focus, line[r, i, :] * aim[r, i, :]]
    ready = [
        fire,
        step,
        x[:, :, 5] / 100,
        x[:, :, 7] / 5000,
        x[:, :, 8] > 0,
        x[:, :, 9],
        x[:, :, 10],
        x[:, :, 14] > 0.1,
    ]
    features = np.stack(base + angles + ready, axis=2)
    # Same capacity and optimization for all three conditional choice models.
    masks = np.array([[1] * k + [0] * (features.shape[2] - k) for k in [2, 6, 14]])
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    truth = who[:, None] == np.arange(10)

    scores, calls = [], []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        folds = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(series[tr], series[te]).any()
            folds.append((tr, te))
        risk = fit(np.c_[np.ones(len(d)), state], event.astype(float), None, series, masks=folds, sample_weight=wt)
        choices = choose(features, m, event, truth, wt, folds, masks)
        if evaluate is not None:
            evaluate(
                split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choices[2]
            )
            continue
        opts = dict(zip(["range", "angles", "ready"], choices, strict=True))
        opts["swap"] = choices[2, r[:, None], rotate(m)] * m
        opts["uniform"] = m / m.sum(1, keepdims=True)
        full = ((choices[2] * risk[:, None] - truth) ** 2).sum(1)
        for name, choice in opts.items():
            q = choice * risk[:, None]
            np.testing.assert_allclose(q.sum(1), risk, atol=1e-6)
            loss = ((q - truth) ** 2).sum(1)
            delta = np.bincount(series, weights=wt * (full - loss))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            actor = q.argmax(1)
            multi = event & (m.sum(1) > 1)
            scores.append(
                dict(
                    split=split,
                    model=name,
                    brier=np.average(loss, weights=wt),
                    ready_minus_model=delta.sum() / wt.sum(),
                    low=low,
                    high=high,
                    eligible=multi.sum(),
                    named=(actor[multi] == who[multi]).sum(),
                    nearest=((target * m).argmax(1)[multi] == who[multi]).sum(),
                )
            )
            prob = q.max(1)
            order = np.lexsort((-prob, d.clock.to_numpy()))
            sel = order[prob[order] >= 0.1]
            sel = sel[np.unique(groups[sel], return_index=True)[1]]
            hits = sel[actor[sel] == who[sel]]
            calls.append(
                dict(
                    split=split,
                    model=name,
                    alerts=len(sel),
                    correct=len(hits),
                    errors=len(sel) - len(hits),
                    expected=prob[sel].sum(),
                    rounds=len(np.unique(groups[event])),
                    before_kill=np.median(lead[hits]) / 64,
                    before_return=np.median(response[hits]) / 64,
                    half_second=(lead[hits] >= 32).sum(),
                )
            )
        print(split, scores[-3], flush=True)
    if evaluate is not None:
        return
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelaywho16_{k}.csv", index=False)


if __name__ == "__main__":
    main()

"""Matched auxiliary trade targets with no forecast feedback. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldchainwin16 import OUT, main, study, winner


def shuffle(event, stratum, rng, only_second):
    out = event.copy()
    for s in np.unique(stratum):
        ix = np.flatnonzero((stratum == s) & ((event > 0) if only_second else True))
        out[ix] = event[rng.permutation(ix)]
        np.testing.assert_array_equal(np.sort(event[ix]), np.sort(out[ix]))
    if only_second:
        np.testing.assert_array_equal(out > 0, event > 0)
    return out


def evaluate(d, x, event, win, series, ids, sample, w, *, return_scores=False):
    n = len(d)
    state = (x[:, 0] * 100 + x[:, 2] * 10 + x[:, 7]).astype(int)
    raw = np.c_[x, np.zeros((n, 2))]
    names = ["direct", "chain", "first", "shuffle", "second_shuffle"]
    rows = []
    count = np.bincount(ids, weights=w)
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        pred = np.full((n, 3, len(names)), np.nan)
        changed = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            assert not (te & tr).any()
            z = (raw - raw[tr].mean(0)) / raw[tr].std(0).clip(0.025)
            data = torch.as_tensor(z.clip(-5, 5), device="cuda", dtype=torch.float32)
            features = data[tr]
            y = torch.as_tensor(win[tr], device="cuda", dtype=torch.float32)
            for j, seed in enumerate((16, 17, 18)):
                rng = np.random.default_rng(1000 * seed + int(f))
                full = shuffle(event[tr], state[tr], rng, False)
                second = shuffle(event[tr], state[tr], rng, True)
                changed.append([(full != event[tr]).mean(), (second != event[tr]).mean()])
                for m, name in enumerate(names):
                    label = dict(shuffle=full, second_shuffle=second).get(name, event[tr])
                    e = torch.as_tensor(label, device="cuda", dtype=torch.long)
                    torch.manual_seed(seed)
                    model = torch.nn.Sequential(
                        torch.nn.Linear(data.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, 4)
                    ).cuda()
                    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05)
                    for _ in range(32):
                        logits = model(features)
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y)
                        if name == "first":
                            binary = torch.stack([logits[:, 1], logits[:, 2:].logsumexp(1)], 1)
                            loss = loss + 0.25 * torch.nn.functional.cross_entropy(binary, (e > 0).long())
                        elif name != "direct":
                            loss = loss + 0.25 * torch.nn.functional.cross_entropy(logits[:, 1:], e)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        pred[te, j, m] = model(data[te])[:, 0].sigmoid().cpu().numpy()
        assert np.isfinite(pred).all()
        for seed, p in [("mean", pred.mean(1))] + [(str(j + 16), pred[:, j]) for j in range(3)]:
            loss = (p - win[:, None]) ** 2
            for j, k in [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (1, 2), (1, 3), (1, 4), (2, 3)]:
                diff = loss[:, j] - loss[:, k]
                sums = np.bincount(ids, weights=w * diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        seed=seed,
                        model=names[j],
                        ref=names[k],
                        brier=np.average(loss[:, j], weights=w),
                        delta=np.average(diff, weights=w),
                        low=lo,
                        high=hi,
                        shuffle_changed=np.mean(changed, axis=0)[0],
                        second_changed=np.mean(changed, axis=0)[1],
                    )
                )
        print(split, rows[-1], flush=True)
    df = pd.DataFrame(rows)
    if return_scores:
        return df
    df.to_csv(OUT / "worldchainaux16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(study, winner=partial(winner, extension=evaluate)))

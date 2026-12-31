"""Ordered two-second casualty outcomes versus matched nonlinear baselines. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from worldlinkfixed16 import OUT, evaluate, fit, outcomes, run, study


def sequence(d, k, dead):
    first, second, ties, src, v = outcomes(d, k, dead, detail=True)
    # 0 none, 1 friendly, 2 opponent, 3 FF, 4 FO, 5 OF, 6 OO, 7 tied.
    y = np.where(first == 3, 0, 1 + (first == 2))
    double = second != 3
    y[double] = 3 + 2 * (first[double] == 2) + (second[double] == 2)
    y[ties.any(1)] = 7
    linked = (
        (src[:, 0] == v[:, 1])
        & (src[:, 1] // 5 == v[:, 0] // 5)
        & (src >= 0).all(1)
        & (src < 10).all(1)
        & np.isin(y, [4, 5])
    )
    counts = np.bincount(y, minlength=8)
    print("counts,linked", counts, linked.sum(), flush=True)
    pd.DataFrame(dict(code=np.arange(8), total=counts, linked=np.bincount(y[linked], minlength=8))).to_csv(
        OUT / "worldlinksequence16_counts.csv", index=False
    )
    return y


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def normalized(x, tr):
    return ((x - x[tr].mean(0)) / x[tr].std(0).clip(0.025)).clip(-5, 5)


def forecast(x, y, wt, masks):
    # Separate standardization for each nested fit, with no contribution from its test series.
    a = tensor(np.stack([np.c_[np.ones(len(x)), normalized(x, t)] for t, _ in masks]))
    w = tensor(np.stack([t * wt for t, _ in masks]))
    w = w / w.sum(1, keepdim=True)
    target = tensor(np.eye(8)[y])
    beta = torch.zeros((len(masks), a.shape[2], 8), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([beta], lr=0.04)
    for _ in range(80):
        out = a.bmm(beta).log_softmax(2)
        loss = -(w * (out * target).sum(2)).sum() + 0.004 * beta[:, 1:].square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    pred = np.full((len(y), 8), np.nan)
    for p, (_, v) in zip(a.bmm(beta).softmax(2).detach().cpu().numpy(), masks, strict=True):
        assert np.isnan(pred[v]).all()
        pred[v] = p[v]
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6)
    return pred


def heads(x, p, merged, y, win, wt, tr, te):
    # Common initialization for every variant of each seed. Equal width throughout.
    raw = normalized(x, tr)
    z = normalized(p, tr)
    m = normalized(merged, tr)
    blank = np.zeros_like(z)
    design = np.stack([np.c_[raw, q] for q in (blank, blank, m, z, z)])
    a = tensor(np.tile(design, (3, 1, 1)))
    w = tensor(wt * tr)
    w = w / w.sum()
    target = tensor(win)
    events = tensor(np.eye(8)[y])
    aux = tensor([0, 1, 0, 0, 1] * 3)[:, None]

    def init(n, h):
        v = torch.empty(3, n, h, device="cuda").uniform_(-(n**-0.5), n**-0.5)
        return v.repeat_interleave(5, 0).requires_grad_()

    torch.manual_seed(16)
    left = init(a.shape[2], 32)
    right = init(32, 9)
    b = torch.zeros(15, 1, 32, device="cuda", requires_grad=True)
    c = torch.zeros(15, 1, 9, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([left, right, b, c], lr=0.01, weight_decay=0.05)

    def forward():
        return F.silu(a.bmm(left) + b).bmm(right) + c

    for _ in range(32):
        out = forward()
        primary = F.softplus(out[:, :, 0]) - target * out[:, :, 0]
        secondary = -(out[:, :, 1:].log_softmax(2) * events).sum(2)
        loss = ((primary + 0.25 * aux * secondary) * w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return forward()[:, :, 0].sigmoid().detach().cpu().numpy().reshape(3, 5, len(x)).mean(0)[:, te]


def test(d, k, eligible, dead, controls, general, both):
    d = d.loc[eligible].reset_index(drop=True)
    k = k[eligible]
    x = both[eligible]
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    y = sequence(d, k, dead[eligible])
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        neural = ["direct", "aux", "unordered", "ordered", "joint"]
        pred = {name: np.full(len(d), np.nan) for name in neural + ["linear", "pool", "stack"]}
        held = np.full((len(d), 8), np.nan)
        prior = held.copy()
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in masks)
            p = forecast(x, y, wt, masks)
            held[te] = p[te]
            prior[te] = np.average(np.eye(8)[y[tr]], axis=0, weights=wt[tr])
            merged = p.copy()
            merged[:, 4:6] = p[:, 4:6].mean(1, keepdims=True)
            np.testing.assert_allclose(merged.sum(1), p.sum(1))
            for name, v in zip(neural, heads(x, p, merged, y, win, wt, tr, te), strict=True):
                pred[name][te] = v
            for name, inputs in dict(linear=x, pool=np.c_[x, merged], stack=np.c_[x, p]).items():
                pred[name][te] = fit(inputs, win, None, ids, masks=[(tr, te)], sample_weight=wt)[te]
        assert all(np.isfinite(v).all() for v in pred.values())
        losses = {name: (v - win) ** 2 for name, v in pred.items()}
        rate = held.copy()
        rate[:, 4:6] = held[:, 4:6].sum(1, keepdims=True) * prior[:, 4:6] / prior[:, 4:6].sum(1, keepdims=True)
        np.testing.assert_allclose(rate.sum(1), held.sum(1))
        flat = held.copy()
        flat[:, 4:6] = held[:, 4:6].mean(1, keepdims=True)
        for name, v in dict(sequence=held, prior=prior, rate=rate, flat=flat).items():
            losses[name] = ((v - np.eye(8)[y]) ** 2).sum(1)
        for model, ref in [
            ("sequence", "prior"),
            ("sequence", "rate"),
            ("sequence", "flat"),
            ("direct", "linear"),
            ("aux", "direct"),
            ("ordered", "direct"),
            ("ordered", "unordered"),
            ("joint", "aux"),
            ("joint", "ordered"),
            ("joint", "linear"),
            ("stack", "linear"),
            ("stack", "pool"),
        ]:
            loss, other = losses[model], losses[ref]
            diff = loss - other
            sums = np.bincount(ids, weights=wt * diff)
            low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
            output.append(
                dict(
                    split=split,
                    model=model,
                    ref=ref,
                    n=len(d),
                    rounds=rounds.max() + 1,
                    brier=wt @ loss / wt.sum(),
                    reference=wt @ other / wt.sum(),
                    delta=wt @ diff / wt.sum(),
                    low=low,
                    high=high,
                )
            )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinksequence16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=partial(study, extension=partial(evaluate, extension=test)))

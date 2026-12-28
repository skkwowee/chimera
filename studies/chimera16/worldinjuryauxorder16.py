"""Training-only casualty order supervision on a shared residual network. Development only."""

from functools import partial

import numpy as np
import torch
from scipy.special import expit
from worldinjurystopper16 import compare, main, study


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def run(rows, calls, d, r, ix, q, use, split, w, fold, model, direct, win, side, labels):
    np.testing.assert_array_equal(labels.sum(1), 1)
    linear = model(direct, 0.998 * win + 0.001, q, w)
    scores = {"linear": expit((direct * linear[fold]).sum(1))}
    names = ["direct", "aux", "sham", "gated", "coarse"]
    m = len(names)
    ps = np.zeros((len(q), m))
    aux = np.zeros((len(q), m, 6))
    raw = gpu(direct[ix])
    y = gpu(win[ix])
    classes = labels[ix]
    collapsed = classes.copy()
    collapsed[:, 2] += collapsed[:, 3]
    collapsed[:, 1] += collapsed[:, 4]
    collapsed[:, [3, 4]] = 0
    rng = np.random.default_rng(617)
    seeds = [16, 17, 18]
    gates = []
    for start in range(0, len(w), 4):
        weights = w[start : start + 4, ix]
        n = len(weights)
        targets = np.broadcast_to(classes, (n, m, *classes.shape)).copy()
        targets[:, 4] = collapsed
        for f, weight in enumerate(weights):
            for s in [-1, 1]:
                for value in np.unique(weight[weight > 0]):
                    ids = np.flatnonzero((side[ix] == s) & (weight == value))
                    targets[f, 2, ids] = classes[rng.permutation(ids)]
            np.testing.assert_allclose(weight @ targets[f, 2], weight @ classes, atol=1e-8)
        targets = gpu(targets.reshape(n * m, len(ix), 6))
        wt = gpu(weights / weights.sum(1, keepdims=True))
        mu = wt @ raw
        sd = (wt @ raw.square() - mu.square()).clamp_min(0.0025).sqrt()
        x = ((raw[None] - mu[:, None]) / sd[:, None]).clamp(-5, 5).repeat_interleave(m, 0)
        offset = (gpu(linear[start : start + n]) @ raw.T).repeat_interleave(m, 0)
        wt = wt.repeat_interleave(m, 0)
        mode = torch.arange(m, device="cuda").repeat(n)
        fi, idx = np.where((fold[ix][None] == np.arange(start, start + n)[:, None]) & use[ix])
        assert not weights[fi, idx].any()
        for seed in seeds:
            torch.manual_seed(seed)

            def param(x, n=n):
                return torch.nn.Parameter(x.expand(n * m, -1, -1).clone())

            a = param(torch.randn(1, raw.shape[1], 24, device="cuda") / np.sqrt(raw.shape[1]))
            b = param(torch.zeros(1, 1, 24, device="cuda"))
            c = param(torch.randn(1, 24, 7, device="cuda") * 0.03)
            bias = param(torch.zeros(1, 1, 7, device="cuda"))
            opt = torch.optim.AdamW([a, b, c, bias], lr=0.008, weight_decay=0.05)
            for _ in range(24):
                out = torch.nn.functional.silu(x @ a + b) @ c + bias
                logit = offset + out[:, :, 0] * 0.25
                primary = (
                    wt
                    * torch.nn.functional.binary_cross_entropy_with_logits(logit, y.expand_as(logit), reduction="none")
                ).sum()
                extra = -(wt * (targets * out[:, :, 1:].log_softmax(-1)).sum(-1)).sum()
                ga, gb, gc, gd = torch.autograd.grad(primary, (a, b, c, bias), retain_graph=True)
                ha, hb, hc, hd = torch.autograd.grad(extra, (a, b, c, bias))
                dot = (ga * ha).sum((1, 2)) + (gb * hb).sum((1, 2))
                allow = (mode != 0) & ((mode != 3) | (dot >= 0))
                gates.append(allow[mode == 3].float().mean().detach())
                scale = allow[:, None, None] * 0.25
                a.grad = ga + scale * ha
                b.grad = gb + scale * hb
                c.grad = gc + 0.25 * hc
                bias.grad = gd + 0.25 * hd
                opt.step()
            with torch.no_grad():
                out = torch.nn.functional.silu(x @ a + b) @ c + bias
                pred = (offset + out[:, :, 0] * 0.25).sigmoid().reshape(n, m, len(ix))
                ps[ix[idx]] += pred[fi, :, idx].cpu().numpy() / len(seeds)
                aux[ix[idx]] += out[:, :, 1:].softmax(-1).reshape(n, m, len(ix), 6)[fi, :, idx].cpu().numpy() / len(
                    seeds
                )
    np.testing.assert_allclose(aux[use].sum(2), 1, atol=1e-6)
    assert ((ps[use] > 0) & (ps[use] < 1)).all()
    scores.update(zip(names, ps.T, strict=True))
    tests = [
        ("direct", "linear"),
        ("aux", "direct"),
        ("aux", "sham"),
        ("aux", "coarse"),
        ("gated", "aux"),
        ("gated", "direct"),
        ("gated", "sham"),
        ("gated", "linear"),
        ("aux", "linear"),
    ]
    compare(
        rows,
        d,
        r,
        use,
        16,
        "value",
        split,
        {k: ((p - win) ** 2)[:, None] for k, p in scores.items()},
        tests,
        ["winner"],
    )
    compare(
        rows,
        d,
        r,
        use,
        16,
        "sequence",
        split,
        {k: ((aux[:, j] - labels) ** 2).sum(1)[:, None] for j, k in enumerate(names)},
        [("aux", "sham"), ("gated", "aux")],
        ["sequence"],
    )
    gate = torch.stack(gates).mean().item()
    for name, p in scores.items():
        for bucket in range(5):
            take = use & (np.floor(p * 5) == bucket)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    bucket=bucket,
                    reads=take.sum(),
                    actual=win[take].sum(),
                    expected=p[take].sum(),
                    gate=gate,
                )
            )
    print(split, gate, rows[-3], flush=True)


if __name__ == "__main__":
    main(partial(study, extension=run), "worldinjuryauxorder16")

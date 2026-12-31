"""Matched nonlinear heads for reply and casualty transitions. Development only."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldinjuryorder16 import OUT, compare, fit, folds, injury_data, load_forecasts


def predict(x, y, state, side, weights, test, *, details=False, coarse=False):
    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    n, d = x.shape
    # Same initialization, independent parameters for direct, auxiliary and integrated.
    models = 3
    width = 32
    scores = np.zeros((n, 15 if details else 4))
    for start in range(0, len(weights), 6):
        wt = gpu(weights[start : start + 6])
        m = len(wt)
        wt = wt / wt.sum(1, keepdim=True)
        raw = gpu(x)
        avg = wt @ raw
        dev = (wt @ raw.square() - avg.square()).clamp_min(0.0025).sqrt()
        z = ((raw[None] - avg[:, None]) / dev[:, None]).clamp(-5, 5)
        z = z.repeat_interleave(models, dim=0)
        weight = wt.repeat_interleave(models, dim=0)
        mode = torch.arange(models, device="cuda").repeat(m)[:, None]
        labels = gpu(state)
        net = gpu((np.arange(8) % 2) - ((np.arange(8) // 2) % 2))
        realized = gpu(side) * (labels @ net)
        held = test[start : start + m]
        fi, ix = np.where(held)
        for seed in (16, 17, 18):
            torch.manual_seed(seed)

            def param(a, m=m):
                return torch.nn.Parameter(a.expand(m * models, -1, -1).clone())

            a = param(torch.randn(1, d, width, device="cuda") / np.sqrt(d))
            b = param(torch.zeros(1, 1, width, device="cuda"))
            c = param(torch.randn(1, width, 9, device="cuda") * 0.025)
            bias = param(torch.zeros(1, 1, 9, device="cuda"))
            beta = param(torch.full((1, 1, 1), 0.5, device="cuda"))
            opt = torch.optim.AdamW([a, b, c, bias, beta], lr=0.012, weight_decay=0.05)

            def forward(z=z, a=a, b=b, c=c, bias=bias):
                return torch.nn.functional.silu(z @ a + b) @ c + bias

            for _ in range(48):
                out = forward()
                logit = out[:, :, 0] + (mode == 2) * beta[:, :, 0] * realized
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, gpu(y).expand_as(logit), reduction="none"
                )
                logp = out[:, :, 1:].log_softmax(-1)
                if coarse:
                    grouped = logp.reshape(*logp.shape[:-1], 2, 4).logsumexp(-2)
                    aux = -(grouped * labels.reshape(n, 2, 4).sum(1)).sum(-1)
                else:
                    aux = -(logp * labels).sum(-1)
                objective = ((loss + 0.5 * (mode != 0) * aux) * weight).sum()
                opt.zero_grad(set_to_none=True)
                objective.backward()
                opt.step()
            with torch.no_grad():
                out = forward().reshape(m, models, n, 9)[fi, :, ix]
                p = out[:, 2, 1:].softmax(1)
                value = (out[:, 2, :1] + beta.view(m, models)[fi, 2, None] * gpu(side[ix])[:, None] * net).sigmoid()
                bits = gpu(np.indices((2, 2, 2)).reshape(3, -1).T)
                marginal = (p @ bits)[:, None, :]
                independent = torch.where(bits.bool(), marginal, 1 - marginal).prod(-1)
                torch.testing.assert_close(independent @ bits, p @ bits, atol=1e-6, rtol=1e-5)
                if details:
                    hard = value.gather(1, p.argmax(1, keepdim=True))
                    marginal_value = (
                        out[:, 2, :1] + beta.view(m, models)[fi, 2, None] * gpu(side[ix])[:, None] * (p @ net)[:, None]
                    ).sigmoid()
                    scores[ix, 4:] += (
                        torch.cat([hard, marginal_value, p[:, 4:].sum(1, keepdim=True), p], 1).cpu().numpy() / 3
                    )
                scores[ix, :4] += (
                    torch.cat(
                        [
                            out[:, :2, 0].sigmoid(),
                            (p * value).sum(1, keepdim=True),
                            (independent * value).sum(1, keepdim=True),
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                    / 3
                )
    return scores


def main():
    d, r, keep, wait, vt, at, _, _, side, _, _, x, y = injury_data()
    bits = 4 * (wait > 0) + 2 * (vt <= 64) + (at <= 64)
    r, x, y, side, state = [a[keep] for a in (r, x, y, side, np.eye(8)[bits])]
    q = np.arange(len(r))
    rows = []
    cal = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        w = train / np.bincount(r)[r]
        co = np.vstack([fit(x, 0.998 * y + 0.001, q, w[b : b + 5], True, pen=30) for b in range(0, len(w), 5)])
        linear = expit((x * co[test.argmax(0)]).sum(1))
        estimates = predict(x, y, state, side, w, test)
        assert np.isfinite(estimates).all() and ((estimates[use] > 0) & (estimates[use] < 1)).all()
        pred = dict(zip(["direct", "aux", "joint", "independent"], estimates.T, strict=True))
        pred["linear"] = linear
        tests = [
            ("direct", "linear"),
            ("aux", "direct"),
            ("joint", "direct"),
            ("joint", "aux"),
            ("joint", "independent"),
            ("joint", "linear"),
        ]
        compare(
            rows,
            d,
            r,
            use,
            0,
            "nonlinear",
            split,
            {k: ((v - y) ** 2)[:, None] for k, v in pred.items()},
            tests,
            ["winner"],
        )
        for key, p in pred.items():
            for bucket in range(5):
                sel = use & (np.floor(p * 5) == bucket)
                cal.append(
                    dict(
                        split=split, model=key, bucket=bucket, reads=sel.sum(), wins=y[sel].sum(), expected=p[sel].sum()
                    )
                )
        print(split, len(w), rows[-1], flush=True)
    for suffix, items in [("scores", rows), ("cal", cal)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryheads16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

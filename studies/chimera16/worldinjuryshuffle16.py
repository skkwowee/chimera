"""Train-fold label permutation and fixed-duration controls. Development only."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldinjuryorder16 import OUT, compare, fit, folds, injury_data, load_forecasts

STEPS = (12, 24, 48, 96)
NAMES = ("direct", "aux", "joint", "sham", "shamJoint")


def shuffle(weights, side, state, seed):
    rng = np.random.default_rng(seed)
    fake = np.zeros((len(weights), *state.shape))
    for f, w in enumerate(weights):
        group = side * w
        for key in np.unique(group[w > 0]):
            ids = np.flatnonzero(group == key)
            fake[f, ids] = state[rng.permutation(ids)]
        for sign in [-1, 1]:
            scale = w * (side == sign)
            np.testing.assert_allclose(scale @ fake[f], scale @ state, atol=1e-9)
        assert not fake[f, w == 0].any()
    return fake


def predict(x, y, state, side, weights, test):
    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    n, d = x.shape
    # Same initialization, independent parameters for direct, auxiliary and integrated.
    models = 5
    width = 32
    scores = {k: np.zeros((n, models)) for k in STEPS}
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

        held = test[start : start + m]
        fi, ix = np.where(held)
        for seed in (16, 17, 18):
            torch.manual_seed(seed)
            fake = gpu(shuffle(weights[start : start + m], side, state, 1000 * seed + start))
            real = labels[None] * (wt[:, :, None] > 0)
            targets = torch.stack([real, real, real, fake, fake], 1).reshape(m * models, n, 8)
            realized = gpu(side) * (targets @ net)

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

            for step in range(1, max(STEPS) + 1):
                out = forward()
                logit = out[:, :, 0] + ((mode == 2) | (mode == 4)) * beta[:, :, 0] * realized
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, gpu(y).expand_as(logit), reduction="none"
                )
                aux = -(out[:, :, 1:].log_softmax(-1) * targets).sum(-1)
                objective = ((loss + 0.5 * (mode != 0) * aux) * weight).sum()
                opt.zero_grad(set_to_none=True)
                objective.backward()
                opt.step()

                if step in scores:
                    with torch.no_grad():
                        out = forward().reshape(m, models, n, 9)[fi, :, ix]
                        result = out[:, :, 0].sigmoid()
                        for model in [2, 4]:
                            p = out[:, model, 1:].softmax(1)
                            value = (
                                out[:, model, :1] + beta.view(m, models)[fi, model, None] * gpu(side[ix])[:, None] * net
                            ).sigmoid()
                            result[:, model] = (p * value).sum(1)
                        scores[step][ix] += result.cpu().numpy() / 3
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

        for step, values in estimates.items():
            assert np.isfinite(values).all() and ((values[use] > 0) & (values[use] < 1)).all()
            pred = dict(zip(NAMES, values.T, strict=True))
            pred["linear"] = linear
            tests = [
                ("direct", "linear"),
                ("aux", "direct"),
                ("joint", "direct"),
                ("joint", "aux"),
                ("aux", "sham"),
                ("joint", "shamJoint"),
                ("sham", "direct"),
                ("aux", "linear"),
                ("joint", "linear"),
            ]
            compare(
                rows,
                d,
                r,
                use,
                0,
                f"steps{step}",
                split,
                {k: ((v - y) ** 2)[:, None] for k, v in pred.items()},
                tests,
                ["winner"],
            )
            for name, p in pred.items():
                for bucket in range(5):
                    sel = use & (np.floor(p * 5) == bucket)
                    cal.append(
                        dict(
                            split=split,
                            step=step,
                            model=name,
                            bucket=bucket,
                            reads=sel.sum(),
                            wins=y[sel].sum(),
                            expected=p[sel].sum(),
                        )
                    )
        print(split, rows[-1], flush=True)
    for suffix, items in [("scores", rows), ("cal", cal)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryshuffle16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Nested series predictions for conditional Site corrections. Development only."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldjoint16 import ensemble
from worldreopen16 import main as run


def correct(z, offset, y, weight, pen, intercept=False):
    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float64, device="cuda")

    w = gpu(weight)
    x = gpu(z.copy())
    mean = (w[:, :, None] * x).sum(1) / w.sum(1, keepdim=True)
    x = x - mean[:, None, :]
    std = ((w[:, :, None] * x.square()).sum(1) / w.sum(1, keepdim=True)).sqrt()
    x = (x / std[:, None, :].clamp_min(0.015)).clamp(-4, 4)
    if intercept:
        x = torch.cat([torch.ones_like(x[:, :, :1]), x], dim=2)
    beta = torch.zeros((len(w), x.shape[2]), device="cuda", dtype=x.dtype)
    for _ in range(12):
        p = (gpu(offset) + (x * beta[:, None]).sum(2)).sigmoid()
        grad = (x * (w * (p - gpu(y)))[:, :, None]).sum(1) + pen * beta
        hess = x.transpose(1, 2) @ (x * (w * p * (1 - p))[:, :, None]) + pen * torch.eye(
            x.shape[2], device="cuda", dtype=x.dtype
        )
        step = torch.linalg.solve(hess, grad[:, :, None]).squeeze(2)
        beta -= step
        if step.abs().max() < 1e-7:
            break
    assert step.abs().max() < 1e-5
    return ((x * beta[:, None]).sum(2)).cpu().numpy()


def main():
    rows = []
    audit = []

    def joint(line, aimed, blocked, later, designs, survived, trade, fire_h, fire_k, helper, opener):
        focus = aimed[:, 3:7]
        aux = np.c_[
            line[:, 3:7].any(1), focus.any(1), (focus[:, 1:] & focus[:, :-1]).any(1), survived, fire_h, fire_k, trade
        ]

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            n = len(g)
            ix = np.arange(n)
            test = use & blocked
            series = pd.factorize(meta.series.to_numpy()[g])[0]
            part = np.random.default_rng(1651).permutation(series.max() + 1)[series] % 3
            # Row zero in each block is the outer refit. Rows 1-3 omit one inner series group.
            weights = np.stack([w] + [w * (part != k) for k in range(3)], 1).reshape(-1, n)
            inner = 4 * np.arange(len(w))[:, None] + 1 + part
            select = np.where(w > 0, inner, 4 * np.arange(len(w))[:, None])
            assert not weights[select, ix].any()
            assert not (w[fold[test], ix[test]] > 0).any()
            z = np.c_[context, extra[ix, target]]
            beta = fit(z, y * 0.998 + 0.001, ix, weights, True, pen=30)
            offset = (beta[select] * z).sum(2)
            b = beta[4 * fold]
            k = context.shape[1]
            raw = (context * b[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, b[:, k:])
            np.testing.assert_allclose((prob * expit(raw)).sum(1), winner, atol=1e-7)
            state = np.c_[context, extra[:, 0]]
            labels = np.c_[later <= 128, y, aux]
            # Exclude the auxiliary network's winner prediction from action corrections.
            sign = np.where(helper < 5, 1.0, -1.0)
            banks = {}
            for mode in ["shared", "detach", "peer"]:
                x = np.c_[designs["peer" if mode == "peer" else "both"], helper < 5, opener < 5]
                net = "ridge_detach" if mode == "detach" else "ridge"
                pred = np.concatenate(
                    [
                        ensemble(x, state, labels, weights[q : q + 16] * blocked, fold, net, all_folds=True)
                        for q in range(0, len(weights), 16)
                    ]
                )
                features = np.delete(pred[select, ix], 1, axis=2)
                banks[mode] = features * sign[None, :, None]
                if mode == "shared":
                    banks["main"] = banks[mode][:, :, [0, 7]]
                    banks["unsigned"] = features
                    banks["raw"] = np.broadcast_to(x[None, :, 1:-2] * sign[None, :, None], (len(w), n, x.shape[1] - 3))
            banks["bias"] = np.zeros((len(w), n, 1))
            banks["adjust"] = banks["shared"]
            losses = {"site": ((winner - y) ** 2)[:, None]}
            for name, features in banks.items():
                for pen in [100, 1000]:
                    shift = correct(features, offset, y, w * blocked, pen, name in ["adjust", "bias"])[fold, ix]
                    updated = (prob * expit(raw + shift[:, None])).sum(1)
                    tag = name + str(pen)
                    losses[tag] = ((updated - y) ** 2)[:, None]
                    audit.append(
                        dict(
                            split=split,
                            model=tag,
                            reads=test.sum(),
                            observed=y[test].mean(),
                            baseline=winner[test].mean(),
                            expected=updated[test].mean(),
                            mean_change=np.abs(updated - winner)[test].mean(),
                            max_change=np.abs(updated - winner)[test].max(),
                        )
                    )
            tests = [(k, "site") for k in losses if k != "site"] + [
                (f"shared{pen}", f"{key}{pen}") for key in ["detach", "peer", "raw", "main"] for pen in [100, 1000]
            ]
            tests += [(f"adjust{pen}", f"bias{pen}") for pen in [100, 1000]]
            compare(rows, meta, g, test, 16, "conditional", split, losses, tests, ["winner"])
            print(split, flush=True)

        return score

    run(joint=joint)
    pd.DataFrame(rows).to_csv(OUT / "worldresid16.csv", index=False, float_format="%.10f")
    pd.DataFrame(audit).to_csv(OUT / "worldresid16_changes.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

"""Rank replay calls by the probability of a correct pair at least half a second early."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from worldblockcal16 import main as run
from worldbroad16 import OUT, compare


def logistic(features, truth, mask, pen=24):
    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float64, device="cuda")

    z = gpu(features)
    y = gpu(truth)
    m = gpu(mask)
    mean = (z * m[:, :, None]).sum(1) / m.sum(1)[:, None]
    var = ((z - mean[:, None]) ** 2 * m[:, :, None]).sum(1) / m.sum(1)[:, None]
    reg = var.clamp_min(0.0025) * pen
    reg[:, 0] = 0
    beta = torch.zeros_like(reg)
    for _ in range(40):
        p = torch.sigmoid((z * beta[:, None]).sum(2))
        grad = (z * (m * (p - y))[:, :, None]).sum(1) + reg * beta
        hess = z.transpose(1, 2) @ (z * (m * p * (1 - p))[:, :, None]) + torch.diag_embed(reg)
        step = torch.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        beta -= step
        if step.abs().max().item() < 1e-7:
            break
    assert step.abs().max().item() < 1e-6
    return beta.cpu().numpy()


def main():
    rows = []
    calls = []

    def study(split, meta, g, mask, fold, lead, tick, mat, tr, score, correct, top_train, conf, hit, top_index):
        def features(index, prob):
            x = mat[index]
            z = logit(prob.clip(1e-5, 1 - 1e-5))
            return np.concatenate([np.stack([np.ones_like(z), z], -1), x[..., -12:], x[..., [2, 3, 11]]], -1)

        x = features(top_train, score)
        test = features(top_index, conf)
        slow = correct * (lead >= 32)
        good = hit & (lead >= 32)

        def predict(y, m, k=None, pen=24):
            b = logistic(x[:, :, :k], y, m, pen)[fold]
            return expit((test[:, :k] * b).sum(1))

        hitprob = predict(correct, tr, 2)
        timing = predict(slow, tr & (correct > 0))
        models = {
            "raw": conf,
            "score": predict(slow, tr, 2),
            "project": predict(slow, tr, 14),
            "direct": predict(slow, tr),
            "conditional": timing * hitprob,
            "joint": timing * predict(correct, tr),
            "strong": predict(slow, tr, pen=96),
        }
        tests = [(name, "score") for name in models if name != "score"] + [
            ("direct", k) for k in ["project", "joint", "conditional", "strong"]
        ]
        losses = {key: np.c_[(p - good) ** 2] for key, p in models.items()}
        compare(rows, meta, g, mask, 16, "reads", split, losses, tests, ["brier"])
        for fraction in [0.05, 0.1, 0.2]:
            loss = {}
            for name, p in models.items():
                peaks = pd.Series(p[mask]).groupby(g[mask]).max().sort_values(ascending=False).to_numpy()
                budget = round(len(peaks) * fraction)
                threshold = peaks[budget - 1]
                cand = np.flatnonzero(mask & (p >= threshold))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, idx = np.unique(g[seq], return_index=True)
                a = seq[idx]
                assert len(a) == budget
                ok = a[good[a]]
                seconds = lead[ok] / 64
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        coverage=fraction,
                        threshold=threshold,
                        rounds=len(peaks),
                        calls=len(a),
                        hits=len(ok),
                        errors=len(a) - len(ok),
                        expected=p[a].sum(),
                        too_soon=hit[a].sum() - len(ok),
                        median_s=np.median(seconds) if len(ok) else np.nan,
                        one_s=(seconds >= 1).sum(),
                    )
                )
                # Negative hits per round with the selected calls fixed for series resampling.
                success = np.zeros(len(g))
                success[ok] = 1
                loss[name] = (-success * np.bincount(g[mask], minlength=len(meta))[g])[:, None]
            compare(
                rows, meta, g, mask, 16, f"top{int(100 * fraction)}", split, loss, tests, ["negative_hits_per_round"]
            )
        print(split, good[mask].sum(), flush=True)

    run(study)
    pd.DataFrame(rows).to_csv(OUT / "worldblocklead16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldblocklead16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

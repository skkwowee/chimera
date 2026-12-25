"""Nested series calibration for first blocked-pair replay calls. Development only."""

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from worldblocked16 import project
from worldbroad16 import OUT, compare, fit
from worldnewhit16 import main as run


def calibrate(x, y, mask, offset):
    # Regularize the logit slope toward one and intercept toward zero.
    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float64, device="cuda")

    z = gpu(logit(x.clip(1e-7, 1 - 1e-7)))
    design = torch.stack([torch.ones_like(z), z], 2)[:, :, : 1 if offset else 2]
    m = gpu(mask)
    actual = gpu(y)
    k = design.shape[2]
    b = gpu(np.zeros((len(x), k)))
    reg = gpu(np.diag([2.0, 8.0][:k]))
    for _ in range(15):
        p = torch.sigmoid(z + (design * b[:, None]).sum(2))
        grad = (design * (m * (p - actual))[:, :, None]).sum(1) + b @ reg
        hess = design.transpose(1, 2) @ (design * (m * p * (1 - p))[:, :, None]) + reg
        step = torch.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        b -= step
        if step.abs().max().item() < 1e-8:
            break
    assert step.abs().max().item() < 1e-6
    return b.cpu().numpy()


def main(study=None, candidates=None):
    rows = []
    calls = []

    def audit(split, meta, g, mask, w, fold, x, predict, u, quiet, label, lead, tick, clocks, h):
        n = len(g)
        series = meta.series.to_numpy()[g]
        ids = np.unique(series)
        inner = np.searchsorted(ids, series) % 2
        pred = predict(x)

        def top(row, prob, hits):
            best = np.zeros(n)
            np.maximum.at(best, row, prob)
            idx = np.full(n, len(row), int)
            np.minimum.at(idx, row, np.where(prob == best[row], np.arange(len(row)), len(row)))
            return best, np.r_[hits, False][idx], idx

        conf, hit, top_index = top(u[quiet], pred[quiet], label[quiet])
        train = w > 0
        available = np.zeros(n, bool)
        available[clocks] = True
        tr = train & available
        weights = (w[:, None, :] * (inner[None, None, :] != np.arange(2)[None, :, None])).reshape(-1, n)
        mat = x[quiet]
        truth = label[quiet]
        coef = np.vstack(
            [
                fit(mat, truth, h, weights[start : start + 5, clocks], True, pen=32)
                for start in range(0, len(weights), 5)
            ]
        )
        score = np.zeros_like(w)
        correct = np.zeros_like(w)
        top_train = np.zeros_like(w, dtype=int)
        row = u[quiet]
        for k, beta in enumerate(coef):
            j = k // 2
            take = tr[j] & (inner == k % 2)
            assert not (take & (weights[k] > 0)).any()
            assert not np.intersect1d(series[take], series[weights[k] > 0]).size
            assert not (tr[j] & mask & (fold == j)).any()
            sel = take[row]
            a = row[sel]
            z = np.exp((mat[sel] * beta).sum(1))
            p = z / (1 + np.bincount(a, z, minlength=n)[a])
            best, good, selected_index = top(a, p, truth[sel])
            score[j, take] = best[take]
            correct[j, take] = good[take]
            top_train[j, take] = np.flatnonzero(sel)[selected_index[take]]
        assert (score[tr] > 0).all()

        if candidates is not None:
            return candidates(
                split,
                meta,
                g,
                mask,
                fold,
                lead,
                tick,
                mat,
                tr,
                score,
                correct,
                top_train,
                conf,
                hit,
                top_index.clip(max=len(mat) - 1),
                pred[quiet],
                row,
                truth,
                w,
                clocks,
                h,
            )
        if study is not None:
            return study(
                split,
                meta,
                g,
                mask,
                fold,
                lead,
                tick,
                mat,
                tr,
                score,
                correct,
                top_train,
                conf,
                hit,
                top_index.clip(max=len(mat) - 1),
            )

        def first(valid):
            seq = np.flatnonzero(valid)
            seq = seq[np.argsort(tick[seq], kind="stable")]
            _, idx = np.unique(g[seq], return_index=True)
            return seq[idx]

        def estimate(chosen, offset=False):
            beta = calibrate(score, correct, chosen, offset)[fold]
            z = logit(conf.clip(1e-7, 1 - 1e-7))
            return expit(z + beta[:, 0] + (0 if offset else beta[:, 1] * z))

        all_reads = estimate(tr)
        for cutoff in [0.3, 0.4, 0.5]:
            selected = np.zeros_like(tr)
            for j in range(len(tr)):
                selected[j, first(tr[j] & (score[j] >= cutoff))] = True
            assert selected.sum(1).min() > 0
            a = first(mask & (conf >= cutoff))
            good = a[hit[a]]
            use = np.zeros(n, bool)
            use[a] = True
            models = {
                "raw": conf,
                "read": all_reads,
                "tail": estimate(tr & (score >= cutoff)),
                "first": estimate(selected),
                "offset": estimate(selected, True),
            }
            loss = {}
            for key, p in models.items():
                p = p.clip(1e-7, 1 - 1e-7)
                loss[key] = np.c_[(p - hit) ** 2, -np.log(np.where(hit, p, 1 - p))]
                calls.append(
                    dict(
                        split=split,
                        model=key,
                        threshold=cutoff,
                        rounds=len(np.unique(g[mask])),
                        calls=len(a),
                        hits=len(good),
                        errors=len(a) - len(good),
                        expected=p[a].sum(),
                        median_s=np.median(lead[good] / 64),
                        half_s=(lead[good] >= 32).sum(),
                        one_s=(lead[good] >= 64).sum(),
                        min_train=selected.sum(1).min(),
                    )
                )
            tests = [(k, "raw") for k in ["read", "tail", "first", "offset"]] + [
                ("first", k) for k in ["read", "tail", "offset"]
            ]
            compare(rows, meta, g, use, 16, f"cut{int(cutoff * 100)}", split, loss, tests, ["brier", "logloss"])
        print(split, flush=True)

    run(project, audit=audit)
    if study is not None or candidates is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldblockcal16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldblockcal16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

"""Nested calibration of delayed damage timing and pair identity. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldrelaypace16 import OUT, choose, evaluate, motion, run


def calibrate(design, valid, y, wt, masks, groups, when, series, sample):
    n = len(y)
    fold = series % 5
    folds = [(fold != k, fold == k) for k in range(5)]
    target = y[:, 16:32]
    event = target.any(1)

    def fit(rows, splits):
        for tr, te in splits:
            assert not np.isin(series[rows][tr], series[rows][te]).any()
        return choose(design[rows], valid[rows], np.ones(rows.sum(), bool), y[rows], wt[rows], splits, masks)

    raw = fit(np.ones(n, bool), folds)
    outputs = {"motion": raw[0, :, 16:32], "static": raw[1, :, 16:32]}

    def gpu(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float64)

    def parts(p):
        late = p[:, 16:32]
        mass = late.sum(1).clip(1e-8, 1 - 1e-8)
        return np.log(mass / (1 - mass)), late / late.sum(1, keepdims=True)

    def temp(train, test, truth, weights):
        grid = torch.linspace(0.3, 2.5, 111, device="cuda", dtype=torch.float64)
        z = gpu(train).clamp_min(1e-30).log()
        scaled = (grid[:, None, None] * z).log_softmax(-1)
        loss = -(scaled * gpu(truth)[None] * gpu(weights)[None, :, None]).sum((1, 2))
        power = grid[loss.argmin()].item()
        q = test**power
        return q / q.sum(1, keepdims=True)

    for tr, te in folds:
        sub = fold[tr]
        inner = fit(tr, [(sub != k, sub == k) for k in np.unique(sub)])
        ids = []
        for a in [0, 1]:
            _, train = parts(inner[a])
            _, test = parts(raw[a, te])
            late = event[tr]
            ids.append(temp(train[late], test, target[tr][late], wt[tr][late]))

        def features(p):
            logit, q = parts(p)
            return np.c_[np.ones(len(p)), logit, q.max(1), p[:, :16].sum(1)]

        x = gpu(features(inner[0]))
        beta = gpu(np.array([0.0, 1.0, 0.0, 0.0]))
        prior = beta.clone()
        penalty = gpu(np.diag([0.1, 1, 2, 2]))
        for _ in range(15):
            p = torch.sigmoid(x @ beta)
            w = gpu(wt[tr])
            step = torch.linalg.solve(
                x.T @ ((w * p * (1 - p))[:, None] * x) + penalty,
                x.T @ (w * (p - gpu(event[tr]))) + penalty @ (beta - prior),
            )
            beta -= step
            if step.abs().max().item() < 1e-7:
                break
        assert step.abs().max().item() < 1e-6
        timing = torch.sigmoid(gpu(features(raw[0, te])) @ beta).cpu().numpy()[:, None]
        outputs.setdefault("identity", np.full(target.shape, np.nan))[te] = (
            raw[0, te, 16:32].sum(1, keepdims=True) * ids[0]
        )
        for name, identity in [("timing", parts(raw[0, te])[1]), ("calibrated", ids[0]), ("static_id", ids[1])]:
            q = timing * identity
            np.testing.assert_allclose(q.sum(1), timing[:, 0])
            outputs.setdefault(name, np.full(target.shape, np.nan))[te] = q
    ref = ((outputs["motion"] - target) ** 2).sum(1)
    np.testing.assert_allclose(np.average(ref, weights=wt), 0.08102446, atol=1e-6)

    def boot(x):
        return np.bincount(series, weights=x, minlength=sample.shape[1])[sample].sum(1)

    rows = []
    for name, q in outputs.items():
        assert np.isfinite(q).all() and not q[~valid[:, 16:32]].any()
        mass = q.sum(1)
        loss = ((q - target) ** 2).sum(1)
        diff = loss - ref
        lo, hi = np.quantile(boot(wt * diff) / boot(wt), [0.025, 0.975])
        quality = dict(
            model=name,
            brier=np.average(loss, weights=wt),
            delta=np.average(diff, weights=wt),
            low=lo,
            high=hi,
            timing_brier=np.average((mass - event) ** 2, weights=wt),
            identity_nll=np.average(-np.log(q[target] / mass[event]), weights=wt[event]),
        )
        for task, probs, labels in [
            ("pair", q, target),
            ("attacker", q.reshape(n, 4, 4).sum(2), target.reshape(n, 4, 4).any(2)),
            ("event", mass[:, None], event[:, None]),
        ]:
            prob = probs.max(1)
            right = labels[np.arange(n), probs.argmax(1)]
            for budget in [10, 30]:
                calls = np.zeros(n, bool)
                for _, te in folds:
                    ranked = np.argsort(-prob, kind="stable")
                    ranked = ranked[te[ranked]]
                    first = np.unique(groups[ranked], return_index=True)[1]
                    calls[ranked[np.sort(first)[:budget]]] = True
                assert calls.sum() == 5 * budget == len(np.unique(groups[calls]))
                hits = calls & right
                rows.append(
                    dict(
                        **quality,
                        task=task,
                        calls=calls.sum(),
                        expected=prob[calls].sum(),
                        hits=hits.sum(),
                        median_ticks=np.median(when[hits]) if hits.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.query("task=='pair' or model=='calibrated'").to_string(index=False))
    out.to_csv(OUT / "worldrelaycal16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, delayed=partial(motion, calibrate=calibrate)))

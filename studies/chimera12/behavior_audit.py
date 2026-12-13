"""Audit behavior forecasts against a timed posture and recent movement logistic baseline."""

import json

import numpy as np
import pandas as pd
from expand import DEST, ROOT, SEEDS, pair, split
from model import MAPS
from scipy.optimize import minimize
from scipy.special import expit
from score import ACTIONS, compare, summarize


def predictors(h, d):
    now = h[:, -1]
    side = np.broadcast_to(np.arange(10) >= 5, now[:, :, 0].shape)
    alive = (now[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)

    def repeat(v):
        return np.broadcast_to(np.asarray(v)[:, None], side.shape)

    features = [
        np.ones_like(side),
        side,
        repeat(d.seconds / 60),
        repeat(d.seconds <= 20),
        repeat(d.seconds > 60),
        repeat(alive[:, 0] / 5),
        repeat(alive[:, 1] / 5),
        now[:, :, 5] / 100,
        now[:, :, 7] / 6000,
        now[:, :, 10],
        now[:, :, 11],
        now[:, :, 12],
        now[:, :, 13],
    ]
    features.extend(repeat(d["map"] == m) for m in MAPS)
    for steps in [1, 4, 10]:
        seg = h[:, -steps - 1 :]
        delta = seg[:, -1] - seg[:, 0]
        dist = np.linalg.norm(delta[:, :, :3], axis=-1)
        turn = np.abs((delta[:, :, 3] + 180) % 360 - 180)
        features.extend(
            [
                np.minimum(dist / (steps * 100), 1.5),
                dist > 200,
                turn / 180,
                turn > 45,
                seg[:, 1:, :, 10].mean(1),
                seg[:, 1:, :, 11].mean(1),
                seg[:, 1:, :, 12].mean(1),
            ]
        )
    return np.stack(features, -1).astype(np.float32)


def logistic(x, y):
    # All five targets have matching masks on this sample, but permit missing area tags.
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1, 5)
    take = (y >= 0).any(1)
    x = x[take].astype(float)
    y = y[take].astype(float)
    mask = y >= 0

    def objective(w):
        scores = x @ w.reshape(-1, 5)
        cost = ((np.logaddexp(0, scores) - y * scores) * mask).sum() + 5 * np.dot(w, w)
        grad = (x.T @ ((expit(scores) - y) * mask)).ravel() + 10 * w
        return cost, grad

    result = minimize(
        objective, np.zeros(x.shape[-1] * 5), method="L-BFGS-B", jac=True, options={"maxiter": 300, "ftol": 1e-8}
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(-1, 5)


def main():
    folders = [ROOT, ROOT / "extra"]
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in folders], ignore_index=True)
    d["pair"] = d.demo.map(pair)
    y = np.concatenate([np.load(p / "behavior.npy") for p in folders])
    x = predictors(np.concatenate([np.load(p / "history.npy") for p in folders]), d)
    held = d[d.fold >= 0].copy()
    probs = {
        k: np.full((len(held), 10, 5), np.nan) for k in ["constant", "logistic", "static_rel", "multi", "relational"]
    }
    for fold in range(8):
        tr, te = split(d, fold)
        probs["logistic"][te] = expit(x[te] @ logistic(x[tr], y[tr]))
        for name in ["static_rel", "multi", "relational"]:
            pred = []
            for seed in SEEDS:
                with np.load(DEST / f"{name}-{seed}-{fold}.npz") as a:
                    np.testing.assert_array_equal(a["index"], te)
                    pred.append(a["behavior"])
                    probs["constant"][te] = a["base"]
            probs[name][te] = np.mean(pred, axis=0)
        print("verified fold", fold, flush=True)
    assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in probs.values())
    report = {}
    for j, name in enumerate(ACTIONS):
        target = y[: len(held), :, j]
        mask = target >= 0
        frame = held.copy()
        for model, v in probs.items():
            frame[model] = (((target - v[:, :, j]) ** 2) * mask).sum(1) / mask.sum(1).clip(min=1)
        t = summarize(frame[mask.any(1)], list(probs))
        report[name] = dict(
            players=int(mask.sum()),
            brier=t.mean().to_dict(),
            contrasts={
                a + "_minus_relational": compare(t, a, "relational") for a in ["static_rel", "logistic", "multi"]
            },
        )
        print(name, report[name]["brier"])
    np.savez_compressed(DEST / "behavior.npz", **probs)
    (DEST / "behavior.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

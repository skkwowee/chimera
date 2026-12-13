"""Reconcile controls and score all trials on identical out-of-fold rows."""

import json

import numpy as np
import pandas as pd
from run import OUT, ROOT, SEEDS
from score import ACTIONS, compare, summarize


def collect(d):
    win = np.zeros(len(d))
    endpoint = np.zeros((len(d), 5))
    behavior = np.zeros((len(d), 10, 5))
    for fold in range(8):
        idx = np.flatnonzero(d.fold == fold)
        for seed in SEEDS:
            with np.load(OUT / f"win-{seed}-{fold}.npz") as a, np.load(OUT / f"endpoint-{seed}-{fold}.npz") as b:
                np.testing.assert_array_equal(idx, a["index"])
                np.testing.assert_array_equal(idx, b["index"])
                win[idx] += a["win"].astype(float) / len(SEEDS)
                behavior[idx] += a["behavior"].astype(float) / len(SEEDS)
                endpoint[idx] += b["p"].astype(float) / len(SEEDS)
    for v in [win, behavior, endpoint]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    np.testing.assert_allclose(endpoint.sum(1), 1, atol=1e-6)
    return win, endpoint, behavior


def main():
    d = pd.read_csv(ROOT / "rows.csv")
    base = pd.read_csv(ROOT / "expanded/predictions.csv")
    pd.testing.assert_frame_equal(d, base[d.columns])
    win, endpoint, behavior = collect(d)
    np.savez_compressed(OUT / "held.npz", win=win, endpoint=endpoint, behavior=behavior)
    results = {}
    tables = []

    def score(name, losses, mask=None):
        frame = d.copy()
        for key, loss in losses.items():
            frame[key] = loss
        if mask is not None:
            frame = frame[mask]
        t = summarize(frame, list(losses))
        tables.append(t.assign(task=name))
        results[name] = dict(
            brier=t.mean().to_dict(), effects={k: compare(t, k, "route") for k in losses if k != "route"}
        )
        print(name, t.mean().round(7).to_dict(), results[name]["effects"]["straight"])

    score("win", {k: (p - d.win) ** 2 for k, p in dict(state=base.state, straight=base.relational, route=win).items()})
    with np.load(ROOT / "endpoint/held.npz") as z:
        np.testing.assert_array_equal(z["idx"], d.index)
        probs = dict(state=z["p"][:, 0], straight=z["p"][:, 2], route=endpoint)
        score("endpoint", {k: ((p - np.eye(5)[z["y"]]) ** 2).sum(1) for k, p in probs.items()})
        outcome = z["y"]
        score("ending", {k: (p[:, 3:].sum(1) - (outcome >= 3)) ** 2 for k, p in probs.items()})
        score(
            "swing_continuing",
            {k: (p[:, 1] / p[:, :3].sum(1) - (outcome == 1)) ** 2 for k, p in probs.items()},
            outcome < 3,
        )
        score(
            "direction",
            {k: (p[:, 2] / (p[:, 0] + p[:, 2]) - (outcome == 2)) ** 2 for k, p in probs.items()},
            np.isin(outcome, [0, 2]),
        )
    y = np.load(ROOT / "behavior.npy")
    with np.load(ROOT / "expanded/behavior.npz") as z:
        for j, name in enumerate(ACTIONS):
            ok = y[:, :, j] >= 0
            preds = dict(straight=z["relational"], route=behavior)
            score(
                name,
                {k: (((p[:, :, j] - y[:, :, j]) ** 2) * ok).sum(1) / ok.sum(1).clip(min=1) for k, p in preds.items()},
                ok.any(1),
            )
    for name, path in [("win", "expanded/metrics.json"), ("endpoint", "endpoint/results.json")]:
        ref = json.loads((ROOT / path).read_text())
        if name == "endpoint":
            ref = ref["five_class"]
        for k, refkey in [("state", "state"), ("straight", "relational")]:
            np.testing.assert_allclose(results[name]["brier"][k], ref["brier"][refkey], rtol=0, atol=1e-12)
    prior = json.loads((ROOT / "expanded/behavior.json").read_text())
    for name in ACTIONS:
        np.testing.assert_allclose(
            results[name]["brier"]["straight"], prior[name]["brier"]["relational"], rtol=0, atol=1e-12
        )
    pd.concat(tables).to_csv(OUT / "series.csv", float_format="%.10f")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

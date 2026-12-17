"""Audit the response mixture without leaking actual victims into winner forecasts."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from traderisk16 import estimate
from trades16 import labels

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    profile = "credit" if "--credit" in sys.argv else "trade"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    i, j, k, a = labels(live)
    slot = np.arange(10)
    allowed = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    eligible = (allowed[i, j].sum(1) >= 2) & live[i, k] & allowed[i, j, a]
    y = np.zeros((n, 10))
    y[i, j] = 1
    assert y.sum(1).max() == 1
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        parts = np.load(OUT / f"{profile}-{split}-parts.npz")
        pred = {}
        for key in ("person", "independent"):
            p = bank[key].astype(float)
            response = p[..., 25:35] * allowed
            mass = response * p[..., 21, None] * live[..., None]
            chance = p[:, :, 0, 22] * p[:, :, 0, 24] + (live * p[..., 21] * p[..., 23]).sum(-1)
            win = chance + (mass.sum(-1) * (p[..., 35] - p[..., 23])).sum(-1)
            np.testing.assert_allclose(win, parts["person" if key == "person" else "peer"], atol=3e-6)
            pred[key] = mass.mean(0)
        if profile == "credit":
            original = np.load(OUT / f"trade-{split}-events.npz")["person"].astype(float)
            pred["trade"] = (original[..., 25:35] * allowed * original[..., 21, None] * live[..., None]).mean(0)
        baseline = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        for control in ["person", "independent"]:
            pred["fixed_" + control] = np.mean([estimate(raw, live, control) for raw in baseline], 0)
        for task in ["any", "victim", "responder", "conditional"]:
            frame = dev.iloc[i[eligible]] if task == "conditional" else dev
            w = weights(frame)

            def metrics(z, task=task):
                if task == "conditional":
                    prob = z[i, j][eligible]
                    prob = prob / prob.sum(-1, keepdims=True).clip(min=1e-20)
                    target = slot == a[eligible, None]
                    return ((prob - target) ** 2).sum(1), (prob.argmax(1) == a[eligible]).astype(float)
                if z.ndim == 3:
                    z = z.sum(1 if task == "responder" else 2)
                target = y
                if task == "responder":
                    target = np.zeros_like(y)
                    target[i, a] = 1
                err = z - target
                return err.sum(1) ** 2 + ((err**2).sum(1) if task != "any" else 0), z.sum(1)

            loss, value = metrics(pred["person"])
            for control, q in pred.items():
                if control == "person" or (q.ndim == 2 and task in ("responder", "conditional")):
                    continue
                prior, ref = metrics(q)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=control,
                        windows=len(frame),
                        rate_or_accuracy=w @ value,
                        ref_rate_or_accuracy=w @ ref,
                        brier=w @ loss,
                        reference=w @ prior,
                        **interval(frame, w, prior - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}audit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

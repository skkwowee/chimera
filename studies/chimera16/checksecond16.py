"""Audit the ordered pair distribution, including the no-second-event outcome."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    profile = "shared" if "--shared" in sys.argv else "second"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    ticks = np.load(OUT / "outcomes-local.npz")["when"][:n]
    times = np.where(ticks > 0, ticks, 321)
    first = (times == times.min(1, keepdims=True)) & (times < 321)
    use = first.sum(1) <= 1
    later = np.where(first, 321, times)
    second = (later == later.min(1, keepdims=True)) & (later < 321)
    y = first[:, :, None] * second[:, None, :] / second.sum(1)[:, None, None].clip(min=1)
    slot = np.arange(10)
    allowed = live[:, :, None] & live[:, None, :] & (slot[:, None] != slot)
    assert not y[~allowed].any()
    print("First ties excluded, ordered windows", sum(~use), second[use].any(1).sum())
    same = slot[:, None] // 5 == slot // 5
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        parts = np.load(OUT / f"{profile}-{split}-parts.npz")
        bank = dict(bank)
        if profile == "shared":
            bank["prior"] = np.load(OUT / f"second-{split}-events.npz")["person"]
        predictions = {}
        for key in ("person", "independent"):
            p = bank[key].astype(float)
            r = live * p[..., 21]
            path = r[..., None] * p[..., 25:35] * allowed
            single = r - path.sum(3)
            win = p[:, :, 0, 22] * p[:, :, 0, 24] + (single * p[..., 23]).sum(2) + (path * p[..., 35:45]).sum((2, 3))
            np.testing.assert_allclose(win, parts["person" if key == "person" else "peer"], atol=3e-6)
            predictions[key] = path.mean(0)
        if profile == "shared":
            predictions["prior"] = (bank["prior"][..., 21, None] * bank["prior"][..., 25:35] * allowed).mean(
                0, dtype=float
            )
        for task in ["any", "same_side", "opposite", "ordered", "known_first"]:
            subset = use & first.any(1) if task == "known_first" else use
            w = weights(dev[subset])

            def score(x, task=task, subset=subset):
                mask = same if task == "same_side" else (~same if task == "opposite" else np.ones_like(same))
                delta = (x - y) * mask
                loss = delta.sum((1, 2)) ** 2
                if task in ("ordered", "known_first"):
                    loss += (delta**2).sum((1, 2))
                return loss[subset], (x * mask).sum((1, 2))[subset]

            if task == "known_first":
                predictions = {
                    key: (bank[key][..., 25:35].mean(0, dtype=float) * first[:, :, None] * allowed) for key in bank
                }
            loss, rate = score(predictions["person"])
            for control in ["independent", "prior"] if profile == "shared" else ["independent"]:
                prior, ref = score(predictions[control])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=control,
                        windows=subset.sum(),
                        observed=w @ score(y)[1],
                        predicted=w @ rate,
                        ref_predicted=w @ ref,
                        brier=w @ loss,
                        reference=w @ prior,
                        **interval(dev[subset], w, prior - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    if profile == "second":
        report = report.drop(columns="control")
    report.to_csv(OUT / f"{profile}audit.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

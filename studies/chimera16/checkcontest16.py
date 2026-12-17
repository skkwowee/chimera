"""Evaluate first damage jointly with no hit on every linked active recipient."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def complete(p):
    total = p.sum(1, keepdims=True)
    return np.concatenate([p, (1 - total).clip(min=0)], 1) / total.clip(min=1)


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    _, truth = outcomes(d, h, first=True)
    n = len(dev)
    valid = truth[:n] >= 0
    y = complete(truth[:n].clip(min=0).astype(float))
    active = valid.any(1)
    recent = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any((1, 3))
    profile = "leader" if "--baseline" in sys.argv else "contest"
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        raw = {k: bank[k].mean(0, dtype=float) * valid for k in ["person", "peer", "event"]}
        if profile == "contest":
            assert raw["person"].sum(1).max() <= 1.00001
        for group, mask in dict(all=active, reply=active & recent, quiet=active & ~recent).items():
            use = mask.any(1)
            frame = dev[use]
            w = weights(frame)

            def mean(a, mask=mask, use=use):
                return (a * mask).sum(1)[use] / mask.sum(1)[use]

            def metrics(p, mean=mean):
                q = complete(p)
                np.testing.assert_allclose(q.sum(1), 1)
                return mean(((q - y) ** 2).sum(1)), mean(1 - q[:, -1]), mean((q[:, -1] - y[:, -1]) ** 2)

            loss, predicted, binary = metrics(raw["person"])
            controls = {"rotated": "peer"}
            if profile == "contest":
                controls["independent"] = "event"
            for control, key in controls.items():
                prior, reference, prior_binary = metrics(raw[key])
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        control=control,
                        windows=use.sum(),
                        recipients=mask.sum(),
                        observed=w @ mean(1 - y[:, -1]),
                        predicted=w @ predicted,
                        ref_predicted=w @ reference,
                        overfull=w @ mean(raw[key].sum(1) > 1.00001),
                        binary=w @ binary,
                        ref_binary=w @ prior_binary,
                        brier=w @ loss,
                        reference=w @ prior,
                        **interval(frame, w, prior - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    report.to_csv(OUT / f"{profile}joint.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

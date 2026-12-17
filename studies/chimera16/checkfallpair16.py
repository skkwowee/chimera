"""Integrate first-loss pair predictions without using observed losses at inference."""

import numpy as np
import pandas as pd
from fallpair16 import I, J, labels
from hazard16 import GROUP, combine
from history16 import OUT, development, load_forecasts
from order16 import context, interval, score, sequence, weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    truth = labels(live[:, I] & live[:, J])[:n]
    valid = context(d, h)[2][:n]
    resolved = np.isin(sequence()[:n], np.arange(1, 7))
    ok = truth.any(1)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"fallpair-{split}-local.npz"))
        old = np.load(OUT / f"order-{split}-local.npz")
        base = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        prior = np.load(OUT / f"hazard-{split}-local.npz")["side"]
        side = {}
        forecasts = {}
        for key, p in (("counts", base), ("history", prior)):
            m = p[:, GROUP].sum(2)
            side[key] = m[:, 1] / m.sum(1).clip(min=1e-30)
            forecasts[key] = np.clip(old["base"] + ((p - old["geometry"]) * old["values"]).sum(1), 0, 1)
        for key, p in q.items():
            u = p[:, J >= 5].sum(1)
            side[key] = np.where(p.sum(1) > 0, u, side["counts"])
            z = combine(base, valid, (np.column_stack([np.zeros(n), side[key]]), None), ("side",))
            forecasts[key] = np.clip(old["base"] + ((z - old["geometry"]) * old["values"]).sum(1), 0, 1)
        joint = q["actual"].reshape(n, 2, 5, 5)
        prod = (
            joint.sum(2, keepdims=True) * joint.sum(3, keepdims=True) / joint.sum((2, 3), keepdims=True).clip(min=1e-30)
        )
        for axis in (2, 3):
            np.testing.assert_allclose(joint.sum(axis), prod.sum(axis), atol=1e-12)
        q["product"] = prod.reshape(n, 50)
        side_truth = np.isin(sequence()[:n], GROUP[1])
        forecasts["inc"] = old["inc"]
        for task, use, loss in (
            ("pair", ok, {k: ((p - truth) ** 2).sum(1) for k, p in q.items()}),
            ("side", resolved, {k: (p - side_truth) ** 2 for k, p in side.items()}),
            ("winner", np.ones(n, bool), {k: (p - y) ** 2 for k, p in forecasts.items()}),
        ):
            frame = dev[use]
            wt = weights(frame)
            for ref in loss:
                if ref == "actual":
                    continue
                a, b = loss[ref][use], loss["actual"][use]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        windows=len(frame),
                        reference=wt @ a,
                        brier=wt @ b,
                        ece=score(forecasts["actual"], y, w)["ece"] if task == "winner" else None,
                        **interval(frame, wt, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "fallpair.csv", index=False)


if __name__ == "__main__":
    main()

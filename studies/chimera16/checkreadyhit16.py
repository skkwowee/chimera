"""Score five-second damage and propagate distribution shifts to round forecasts."""

import numpy as np
import pandas as pd
from convert16 import I, J, interval, score, weights
from firstrike16 import labels
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    obs = labels(valid, 320)[:n]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"readyhit-{split}-local.npz"))
        q["focus"] = np.load(OUT / f"gazeedge-{split}-local.npz")["focus"]
        old = np.load(OUT / f"order-{split}-local.npz")
        z = np.load(OUT / f"reaction-{split}-local.npz")["conditional"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        value = (z[..., 1] + z[..., 3]) * effect[:, J] + z[..., 2] * effect[:, I]
        preds = {"inc": old["inc"]}
        damage = {}
        for key, p in q.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~valid[:n]].max() < 1e-8
            damage[key] = ((p - obs) ** 2).sum(1)
            delta = (p[:, :50] - q["focus"][:, :50]) * value
            preds[key] = np.clip(old["behavior"] + delta.sum(1), 0, 1)
            if key == "ready":
                np.save(OUT / f"readychange-{split}-local.npy", delta)
        for task, loss in (("damage", damage), ("winner", {k: (p - y) ** 2 for k, p in preds.items()})):
            for key, ref in (
                ("held", "focus"),
                ("ready", "focus"),
                ("ready", "held"),
                ("ready", "peer"),
                ("ready", "inc"),
            ):
                if ref not in loss:
                    continue
                a, b = loss[ref], loss[key]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(preds[key], y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "readyhit.csv", index=False)


if __name__ == "__main__":
    main()

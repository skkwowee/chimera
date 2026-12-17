"""Fixed sensitivity tests redistributing only hidden-opponent probabilities."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from social16 import peer_index


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    _, h, _, _ = development()
    live = h[:, -1, :, 5] > 0
    label = labels(live[:, I] & live[:, J], 320)[:n, :50]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    hidden = live[:n, :, None] & live[:n, None, :] & (side[:, None] != side) & ~seen[:, -2:].any(1)
    prior = hidden & seen[:, :-2].any(1)
    perm = peer_index(hidden.reshape(-1, 10)).reshape(hidden.shape)
    alt = np.take_along_axis(prior, perm, 2)
    np.testing.assert_array_equal(alt.sum(2), prior.sum(2))
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50]
        old = np.load(OUT / f"order-{split}-local.npz")
        count = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        base = np.clip(old["base"] + ((count - old["geometry"]) * old["values"]).sum(1), 0, 1)
        z = np.load(OUT / f"reaction-{split}-local.npz")["conditional"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        value = (z[..., 1] + z[..., 3]) * effect[:, J] + z[..., 2] * effect[:, I]
        mask = hidden[:, I, J]
        mass = (p * mask).reshape(n, 10, 5)

        def rebalance(factor, flag, mass=mass, p=p, mask=mask):
            q = mass * (1 + (factor - 1) * flag[:, I, J].reshape(n, 10, 5))
            q *= mass.sum(2, keepdims=True) / q.sum(2, keepdims=True).clip(min=1e-100)
            q = np.where(mask, q.reshape(n, 50), p)
            np.testing.assert_allclose(q.reshape(n, 10, 5).sum(2), p.reshape(n, 10, 5).sum(2), atol=1e-12)
            return q

        probs = dict(base=p, boost=rebalance(1.25, prior), reduce=rebalance(0.8, prior), rotated=rebalance(1.25, alt))
        forecasts = {k: np.clip(base + ((q - p) * value).sum(1), 0, 1) for k, q in probs.items()}
        # The no-damage class is invariant and cancels in score differences.
        none = (1 - p.sum(1) - (1 - label.sum(1))) ** 2
        for key, ref in (("boost", "base"), ("reduce", "base"), ("boost", "rotated")):
            for task in ("damage", "winner"):
                if task == "damage":
                    a, b = [((probs[k] - label) ** 2).sum(1) + none for k in (ref, key)]
                else:
                    a, b = [(forecasts[k] - y) ** 2 for k in (ref, key)]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(forecasts[key], y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "hiddenmass.csv", index=False)


if __name__ == "__main__":
    main()

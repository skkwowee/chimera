"""Match both player marginals while retaining a simpler model's pair odds ratios."""

import numpy as np
import pandas as pd
from fallpair16 import I, J
from history16 import OUT, load_forecasts
from order16 import interval, score, weights


def match(q, seed):
    # Zero rows and columns belong to invalid or inactive players.
    rows = q.sum(3, keepdims=True)
    cols = q.sum(2, keepdims=True)
    z = np.where((rows > 0) & (cols > 0), seed + 1e-10, 0)
    for i in range(5000):
        z *= rows / z.sum(3, keepdims=True).clip(min=1e-100)
        z *= cols / z.sum(2, keepdims=True).clip(min=1e-100)
        if i % 10 == 0 and abs(z.sum(3, keepdims=True) - rows).max() < 1e-10:
            break
    for axis in (2, 3):
        np.testing.assert_allclose(z.sum(axis), q.sum(axis), atol=1e-9, rtol=0)
    return z


def main():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        q = data["joint"]
        v = data["value"].reshape(q.shape)
        base = data["base"]
        full = data["pred"]
        terms = data["terms"]
        active = abs(data["players"]).max(1) > 0.001
        top = abs(data["players"]).argmax(1)
        for fraction in (0, 0.5, 1):
            player = (terms[:, :, 0] + terms[:, :, 2] * fraction) @ np.eye(10)[I] + (
                terms[:, :, 1] + terms[:, :, 2] * (1 - fraction)
            ) @ np.eye(10)[J]
            np.testing.assert_allclose(base + player.sum(1) + data["clipping"], full, atol=1e-12)
            changed = (abs(player).argmax(1) != top) & active
            rows.append(
                dict(
                    split=split,
                    test="credit",
                    control=str(fraction),
                    windows=active.sum(),
                    changed=changed.sum(),
                    rate=changed.sum() / active.sum(),
                )
            )
        models = np.load(OUT / f"fallpair-{split}-local.npz")
        for name, seed in (
            ("independent", np.ones_like(q)),
            ("basic", models["basic"]),
            ("rotated", models["rotated"]),
        ):
            z = match(q, seed.reshape(q.shape))
            delta = ((q - z) * v).sum((1, 2, 3))
            alt = np.clip(base + ((z - data["uniform"]) * v).sum((1, 2, 3)), 0, 1)
            for test, p, ref in (("increment", np.clip(base + delta, 0, 1), base), ("replacement", full, alt)):
                a, b = (ref - y) ** 2, (p - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        test=test,
                        control=name,
                        windows=len(dev),
                        reference=w @ a,
                        brier=w @ b,
                        mean_abs=w @ abs(delta),
                        ece=score(p, y, w)["ece"],
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "fallmatch.csv", index=False)


if __name__ == "__main__":
    main()

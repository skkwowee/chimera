"""Separate intermediate loss quality from the incremental winner value of a feature."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import sequence
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    y = dev.win.to_numpy()
    target = np.eye(8)[sequence()[: len(dev)]]
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        full = old["prob"]
        base = old["base"]
        val = old["values"]
        geom = old["geometry"]
        actual = old["behavior"]
        np.testing.assert_allclose(actual, np.clip(base + ((full - geom) * val).sum(1), 0, 1), atol=1e-12, rtol=0)
        parts = dict(np.load(OUT / f"orderparts-{split}-local.npz"))
        for name, q in dict(geometry=geom, **parts).items():
            reduced = np.clip(base + ((q - geom) * val).sum(1), 0, 1)
            added = np.clip(base + ((full - q) * val).sum(1), 0, 1)
            for task, p, ref in (("sequence", full, q), ("winner", actual, reduced), ("increment", added, base)):
                if task == "sequence":
                    a = ((target - ref) ** 2).sum(1)
                    b = ((target - p) ** 2).sum(1)
                    extra = {}
                else:
                    a = (y - ref) ** 2
                    b = (y - p) ** 2
                    shift = p - ref
                    alignment = 2 * w @ (shift * (y - ref))
                    cost = w @ (shift**2)
                    np.testing.assert_allclose(alignment - cost, w @ (a - b), atol=1e-12)
                    high = abs(shift) > 0.05
                    extra = dict(
                        ece=score(p, y, w)["ece"],
                        alignment=alignment,
                        cost=cost,
                        large=int(high.sum()),
                        large_gain=w[high] @ (a - b)[high],
                        flat_gain=(a - b).mean(),
                    )
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        omitted=name,
                        reference=w @ a,
                        brier=w @ b,
                        **interval(dev, w, a - b),
                        **extra,
                    )
                )
    t = pd.DataFrame(rows)
    assert len(t) == 36
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t.split == "maps"].round(7).to_string(index=False))
    t.to_csv(OUT / "orderparts.csv", index=False)


if __name__ == "__main__":
    main()

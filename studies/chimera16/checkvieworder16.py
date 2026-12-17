"""Compare visibility-conditioned sequence forecasts and their integrated winner changes."""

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
        data = dict(np.load(OUT / f"vieworder-{split}-local.npz"))
        data["previous"] = old["prob"]
        pred = {"inc": old["inc"]}
        for key, q in data.items():
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
            pred[key] = np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1)
        np.testing.assert_allclose(pred["previous"], old["behavior"], atol=1e-12, rtol=0)
        for key, ref in (
            ("static", "previous"),
            ("utility", "static"),
            ("utility", "previous"),
            ("utility", "peer"),
            ("utility", "inc"),
        ):
            for task in ("sequence", "winner"):
                if task == "sequence":
                    if ref == "inc":
                        continue
                    a = ((data[ref] - target) ** 2).sum(1)
                    b = ((data[key] - target) ** 2).sum(1)
                    extra = {}
                else:
                    a = (pred[ref] - y) ** 2
                    b = (pred[key] - y) ** 2
                    high = abs(pred[ref] - pred[key]) > 0.05
                    extra = dict(
                        ece=score(pred[key], y, w)["ece"], large=int(high.sum()), large_gain=w[high] @ (a - b)[high]
                    )
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        brier=w @ b,
                        reference=w @ a,
                        **interval(dev, w, a - b),
                        **extra,
                    )
                )
        np.savez(OUT / f"viewwin-{split}-local.npz", **pred)
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "vieworder.csv", index=False)


if __name__ == "__main__":
    main()

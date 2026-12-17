"""Score movement assignment and the live-pair denominator separately."""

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
        p = dict(np.load(OUT / f"pace-{split}-local.npz"))
        p.update(dict(np.load(OUT / f"pacecount-{split}-local.npz")))
        p["full"] = old["prob"]
        p["omit"] = np.load(OUT / f"orderparts-{split}-local.npz")["speed"]
        forecasts = {}
        errors = {}
        for name, q in p.items():
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
            assert q.min() >= 0 and q.max() <= 1
            forecasts[name] = np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1)
            errors[name] = ((q - target) ** 2).sum(1)
        np.testing.assert_allclose(forecasts["full"], old["behavior"], atol=1e-12)
        forecasts["inc"] = old["inc"]
        for key, ref in (
            ("team", "full"),
            ("person", "team"),
            ("person", "peer"),
            ("person", "full"),
            ("roster", "omit"),
            ("normalized", "roster"),
            ("weighted", "roster"),
            ("normalized", "weighted"),
            ("normalized", "full"),
            ("person", "inc"),
        ):
            for task in ("sequence", "winner"):
                if task == "sequence":
                    if ref == "inc":
                        continue
                    a, b = errors[ref], errors[key]
                    extra = {}
                else:
                    a = (forecasts[ref] - y) ** 2
                    b = (forecasts[key] - y) ** 2
                    high = abs(forecasts[key] - forecasts[ref]) > 0.05
                    extra = dict(
                        ece=score(forecasts[key], y, w)["ece"], large=high.sum(), large_gain=w[high] @ (a - b)[high]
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
    t = pd.DataFrame(rows)
    assert len(t) == 38
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t.split == "maps"].round(7).to_string(index=False))
    t.to_csv(OUT / "pace.csv", index=False)


if __name__ == "__main__":
    main()

"""Score multi-attacker risk with eligible target observations weighted equally within each round."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score
from sklearn.metrics import average_precision_score
from sync16 import eligible, target

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    r, t = eligible(h)
    y = target(h, r, t)
    assert (len(r), np.unique(r).size, y.sum(), np.unique(r[y > 0]).size) == (92050, 12294, 259, 243)
    cache = np.load(OUT / "outcomes-local.npz")
    delay = cache["damage"][r, :, t]
    when = cache["when"][r]
    hits = (delay > 0) & (delay <= 128) & (h[r, -1, :, 5] > 0)
    strict = ((hits & ((when == 0) | (when >= delay))).sum(1) >= 2).astype(float)
    assert strict.sum() == 257 and (strict <= y).all()
    frame = dev.iloc[r]
    w = weights(frame)
    np.testing.assert_allclose(w.sum(), 1)
    rows = []
    for split in ("teams", "maps"):
        p = dict(np.load(OUT / f"sync-{split}-local.npz"))
        assert all(v.shape == y.shape and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in p.values())
        for name, label in (("cut", y), ("strict", strict)):
            for ref in ("base", "rotated", "lag"):
                a = (p[ref] - label) ** 2
                b = (p["sync"] - label) ** 2
                rows.append(
                    dict(
                        split=split,
                        label=name,
                        control=ref,
                        reference=w @ a,
                        reference_ap=average_precision_score(label, p[ref], sample_weight=w),
                        ap=average_precision_score(label, p["sync"], sample_weight=w),
                        **score(p["sync"], label, w),
                        **interval(frame, w, a - b),
                    )
                )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(
        table[
            [
                "split",
                "label",
                "control",
                "reference",
                "brier",
                "gain",
                "lower",
                "upper",
                "improved",
                "auc",
                "ap",
                "ece",
            ]
        ]
        .round(8)
        .to_string(index=False)
    )
    table.to_csv(OUT / "sync.csv", index=False)


if __name__ == "__main__":
    main()

"""Update winner odds by the extra expected losses from opponent-aware risk."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score
from scipy.special import expit, logit

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    live = h[: len(dev), -1, :, 5] > 0
    sign = np.where(np.arange(10) < 5, -1, 1)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        bank = np.load(OUT / f"marginal-{split}-events.npz")
        risk = {k: bank[k][..., 20].mean(0, dtype=float) * live for k in bank.files}
        for name, diff in dict(
            integrated=risk["person"] - risk["event"],
            rotated=risk["peer"] - risk["event"],
            specific=risk["person"] - risk["peer"],
        ).items():
            gap = diff @ sign
            for scale in [0.25, 0.5, 1.0]:
                p = expit(logit(base) + scale * gap)
                gain = (base - y) ** 2 - (p - y) ** 2
                m = score(p, y, w)
                rows.append(
                    dict(
                        split=split,
                        mode=name,
                        scale=scale,
                        absolute_shift=w @ abs(p - base),
                        brier=m["brier"],
                        ece=m["ece"],
                        auc=m["auc"],
                        **interval(dev, w, gain),
                    )
                )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "gap.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

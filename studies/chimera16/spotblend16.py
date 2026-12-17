"""Check additive spotting and objective progress corrections under development transfer."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    post = h[: len(dev), -1, 0, 13] > 0
    w = weights(dev)
    y = dev.win.to_numpy(float)
    rows = []
    for split in ("teams", "maps"):
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        progress = np.load(OUT / f"zoneodds-{split}-local.npz")["plant"]
        after = np.load(OUT / f"converge-{split}-local.npz")["mix_event"]
        phase = np.where(post, after, progress)
        shifts = np.load(OUT / f"spotpath-{split}-local.npz")
        for label, start in [("incumbent", inc), ("phase", phase)]:
            for mode in ("shared", "both"):
                p = (start + shifts[mode]).clip(0, 1)
                for control, q in dict(base=inc, previous=start).items():
                    if label == "incumbent" and control == "previous":
                        continue
                    loss = (q - y) ** 2
                    change = loss - (p - y) ** 2
                    by = pd.Series(w * change).groupby(dev.series.to_numpy()).sum()
                    leave = (change @ w - by) * len(by) / (len(by) - 1)
                    rows.append(
                        dict(
                            split=split,
                            start=label,
                            adjustment=mode,
                            control=control,
                            minimum_leave_one_out=leave.min(),
                            reference=w @ loss,
                            **score(p, y, w),
                            **interval(dev, w, change),
                        )
                    )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(
        t[
            [
                "split",
                "start",
                "adjustment",
                "control",
                "brier",
                "gain",
                "lower",
                "upper",
                "improved",
                "ece",
                "minimum_leave_one_out",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(OUT / "spotblend.csv", index=False)


if __name__ == "__main__":
    main()

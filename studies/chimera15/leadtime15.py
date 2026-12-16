"""Decompose map and team gains by realized first exit time, for diagnosis only."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from pacelead15 import outcomes
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    frame = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    ix = dev.index.get_indexer(frame.index)
    assert len(ix) == 571 and (ix >= 0).all()
    w = weights(frame)
    ticks = np.load(DEST / "firsttick_local.npy")[ix, :10]
    earliest = np.where(ticks > 0, ticks, np.inf).min(1)
    bins = np.searchsorted([640, 1280, 1920], earliest)
    source = pd.read_csv(DEST / "pacelead.csv")
    rows = []
    for split in ("teams", "maps"):
        for seconds in (10, 20, 30):
            for task, y in zip(("unequal", "lead"), outcomes(ticks, seconds), strict=True):
                key = f"{task}{seconds}"
                pred = np.load(DEST / f"pacelead-{split}-{key}-local.npz")
                old = (pred["direct"][ix] - y) ** 2
                new = (pred["current"][ix] - y) ** 2
                prior = source[
                    (source.split == split)
                    & (source["sample"] == "first")
                    & (source.task == key)
                    & (source.control == "direct")
                ]
                assert len(prior) == 1
                for i, name in enumerate(("by10", "after10to20", "after20to30", "noneby30")):
                    mask = bins == i
                    rows.append(
                        dict(
                            split=split,
                            task=key,
                            first_exit=name,
                            windows=mask.sum(),
                            mass=w @ mask,
                            reference=w @ (mask * old),
                            brier=w @ (mask * new),
                            **interval(frame, w, mask * (old - new)),
                        )
                    )
                for column in ("reference", "brier", "gain"):
                    np.testing.assert_allclose(sum(row[column] for row in rows[-4:]), prior.iloc[0][column], atol=1e-10)
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "leadtime.csv", index=False)
    print(report[report.task.isin(["unequal30", "lead30"])].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

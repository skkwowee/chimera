"""Separate spatial features from duration weighting on quiet observations."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from footprint15 import MODES
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    assert len(first) == 571
    subset = dict(first=first, window=dev[q], balanced=dev[q])
    subset.update({str(i): dev[q & (dev.seconds == i)] for i in range(15, 61, 5)})
    rows = []
    for suffix in ("", "maps"):
        name = "footprint" + suffix
        pred = {k: np.load(DEST / f"{name}-{k}.npy").mean(0) for k in MODES}
        for sample, frame in subset.items():
            ix = dev.index.get_indexer(frame.index)
            assert (ix >= 0).all()
            y = frame.win.to_numpy()
            w = weights(frame) if sample != "window" else np.full(len(ix), 1 / len(ix))
            for a, b in [("base", "moving"), ("weighted", "round"), ("round", "moving"), ("weighted", "base")]:
                old = (pred[a][ix] - y) ** 2
                new = (pred[b][ix] - y) ** 2
                rows.append(
                    dict(
                        split=suffix or "teams",
                        sample=sample,
                        control=a,
                        recipe=b,
                        windows=len(ix),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
        saved = pd.read_csv(DEST / f"{name}_winner.csv")
        ref = saved[(saved.group == "quiet") & (saved.control == "base") & (saved.recipe == "moving")].iloc[0]
        match = [
            r
            for r in rows
            if r["split"] == (suffix or "teams") and r["sample"] == "balanced" and r["control"] == "base"
        ]
        assert len(match) == 1
        np.testing.assert_allclose(match[0]["gain"], ref.gain, atol=1e-9)
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "footprintquiet.csv", index=False)
    print(table[table["sample"].isin(["first", "window"])].to_string(index=False))


if __name__ == "__main__":
    main()

"""Measure synchronization conditional on disrupting recency in both controls."""

import sys

import numpy as np
import pandas as pd
from checkhistory16 import main
from checksocial16 import behavior, verify_behavior
from history16 import OUT, development, load_forecasts, windows
from timing16 import MODES

# isort: split
from firstweight15 import interval
from swing15 import weights


def alignment():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    cache = np.load(OUT / "timingevents-local.npz")
    eligible = cache["valid"] & (cache["peer"] != np.arange(10))
    sel = eligible.any(1)
    report = []
    source = pd.read_csv(OUT / "timing.csv")
    events = pd.read_csv(OUT / "timingevents.csv")
    for split in ["teams", "maps"]:
        pred = np.load(OUT / f"timingevents-{split}.npy")
        for sample, frame in dict(all=dev, first=first, quiet=dev[q]).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            loss = []
            for key in ["independent", "shared"]:
                p = np.load(OUT / f"timing-{split}-{key}.npy").mean(0)[ix]
                loss.append((p - frame.win.to_numpy()) ** 2)
                ref = source[
                    (source.split == split) & (source.control == key) & (source["sample"] == sample)
                ].reference.item()
                np.testing.assert_allclose(w @ loss[-1], ref, atol=1e-9)
            report.append(
                dict(
                    split=split,
                    sample=sample,
                    event="win",
                    independent=w @ loss[0],
                    shared=w @ loss[1],
                    **interval(frame, w, loss[0] - loss[1]),
                )
            )
        frame = dev[sel]
        w = weights(frame)
        for j, event in enumerate(["movement", "turn", "health_loss", "inactive"]):
            loss = []
            for key in ["independent", "shared"]:
                raw = (pred[MODES.index(key), :, :, j] - cache["label"][:, :, j]) ** 2
                loss.append((raw * eligible).sum(1)[sel] / eligible.sum(1)[sel])
                ref = events[
                    (events.split == split) & (events.control == key) & (events.event == event)
                ].reference.item()
                np.testing.assert_allclose(w @ loss[-1], ref, atol=1e-9)
            report.append(
                dict(
                    split=split,
                    sample="linked",
                    event=event,
                    independent=w @ loss[0],
                    shared=w @ loss[1],
                    **interval(frame, w, loss[0] - loss[1]),
                )
            )
    out = pd.DataFrame(report)
    np.testing.assert_allclose(out.independent - out.shared, out.gain, atol=1e-10)
    print(out.round(6).to_string(index=False))
    out.to_csv(OUT / "alignment.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv, "timing", MODES)
    if "--test" not in sys.argv:
        behavior("timingevents", MODES)
        verify_behavior("timingevents", MODES)
        alignment()

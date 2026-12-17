"""Measure whether the next active teammate would be predicted as accurately."""

import sys

import numpy as np
import pandas as pd
from checkhistory16 import main
from history16 import OUT, load_forecasts
from social16 import MODES

# isort: split
from firstweight15 import interval
from swing15 import weights


def behavior(prefix="behavior", modes=MODES):
    dev, _, _ = load_forecasts()
    cache = np.load(OUT / f"{prefix}-local.npz")
    labels, peer, valid = (cache[k] for k in ("label", "peer", "valid"))
    eligible = valid & (peer != np.arange(10))
    ix = eligible.any(1)
    frame = dev[ix]
    w = weights(frame)
    rows = []
    for split in ["teams", "maps"]:
        pred = np.load(OUT / f"{prefix}-{split}.npy")
        assert pred.shape == (len(modes), len(dev), 10, 4) and 0 <= pred.min() <= pred.max() <= 1
        for j, event in enumerate(["movement", "turn", "health_loss", "inactive"]):

            def score(p, j=j):
                return (((p - labels[:, :, j]) ** 2) * eligible).sum(1)[ix] / eligible.sum(1)[ix]

            p = pred[0, :, :, j]
            own = score(p)
            controls = {mode: pred[i, :, :, j] for i, mode in enumerate(modes) if mode not in ("person", "winner")}
            controls["swap"] = np.take_along_axis(p, peer, axis=1)
            for mode, q in controls.items():
                ref = score(q)
                rows.append(
                    dict(
                        split=split,
                        event=event,
                        windows=len(frame),
                        players=int(eligible.sum()),
                        control=mode,
                        reference=w @ ref,
                        brier=w @ own,
                        **interval(frame, w, ref - own),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-9)
    assert len(report) == 40 and np.isfinite(report.select_dtypes("number")).all().all()
    print(report[report.control.isin(["swap", "state"])].round(6).to_string(index=False))
    report.to_csv(OUT / f"{prefix}.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv, "social", MODES)
    if "--test" not in sys.argv:
        behavior()


def verify_behavior(prefix="behavior", modes=MODES):
    dev, _, _ = load_forecasts()
    cache = np.load(OUT / f"{prefix}-local.npz")
    peer = cache["peer"]
    rows, slots = np.where(cache["valid"] & (peer != np.arange(10)))
    frame = dev.iloc[rows][["series", "demo", "round"]].copy()
    frame["window"] = rows
    table = pd.read_csv(OUT / f"{prefix}.csv")
    assert len(table) == 40 and not table.duplicated(["split", "control", "event"]).any()
    for split in ("teams", "maps"):
        p = np.load(OUT / f"{prefix}-{split}.npy")
        for rec in table[table.split == split].itertuples():
            j = ("movement", "turn", "health_loss", "inactive").index(rec.event)
            y = cache["label"][rows, slots, j]
            assert len(y) == rec.players and len(np.unique(rows)) == rec.windows
            for mode, expected in [(rec.control, rec.reference), ("person", rec.brier)]:
                pred = p[0, rows, peer[rows, slots], j] if mode == "swap" else p[modes.index(mode), rows, slots, j]
                frame["loss"] = (y - pred.astype(float)) ** 2
                score = (
                    frame.groupby(["series", "demo", "round", "window"])
                    .loss.mean()
                    .groupby(level=[0, 1, 2])
                    .mean()
                    .groupby(level=0)
                    .mean()
                    .mean()
                )
                np.testing.assert_allclose(score, expected, atol=1e-8)
    print("Verified player scores", len(table))

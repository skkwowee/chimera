"""Compare the intended assignment to average loss across all four cyclic shifts."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    initial = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    ticks = np.load(DEST / "firsttick_local.npy")[: len(dev), :10]
    out = ((ticks > 0) & (ticks <= 1920)).reshape(-1, 2, 5).sum(2)
    report = pd.read_csv(DEST / "gapcontrols.csv")
    rows = []
    for split in ("teams", "maps"):
        for task, target in [("win", dev.win.to_numpy()), ("net", out[:, 1] - out[:, 0])]:
            pred = np.load(DEST / f"gapcontrols-{split}-{task}-local.npz")
            for sample, frame in dict(first=initial, window=dev[q]).items():
                ix = dev.index.get_indexer(frame.index)
                w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
                errors = {k: (pred[k][ix] - target[ix]) ** 2 for k in pred.files}
                ref = report[(report.split == split) & (report.task == task) & (report["sample"] == sample)]
                assert len(ref) == len(errors) - 1
                new = errors["forecast"]
                for row in ref.itertuples():
                    np.testing.assert_allclose([row.reference, row.brier], [w @ errors[row.control], w @ new])
                wrong = np.stack([errors[f"shift{k}"] for k in range(1, 5)])
                old = wrong.mean(0)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        sample=sample,
                        windows=len(ix),
                        reference=w @ old,
                        brier=w @ new,
                        shifts_beaten=int(((wrong @ w) > (w @ new)).sum()),
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "gapshifts.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

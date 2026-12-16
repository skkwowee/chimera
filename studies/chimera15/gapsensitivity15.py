"""Check how winner comparisons vary across clocks and series composition."""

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
    quiet = dev[q].sort_values("seconds")
    cohort = {"window": dev[q], "balanced": dev[q]}
    for threshold in (0, 30, 45, 60):
        cohort[f"after{threshold}"] = quiet[quiet.seconds >= threshold].drop_duplicates(["series", "demo", "round"])
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:
        tree = np.load(DEST / f"gapcontrols-{split}-win-local.npz")
        matched = np.load(DEST / f"gapmatch-{split}-win-local.npz")
        net = np.load(DEST / f"widepool{suffix}-moving.npy").mean(0)
        baseline = np.load(DEST / f"widepool{suffix}-unweighted.npy").mean(0)
        np.testing.assert_allclose(tree["forecast"], matched["forecast"], equal_nan=True)
        for sample, frame in cohort.items():
            ix = dev.index.get_indexer(frame.index)
            w = np.full(len(frame), 1 / len(frame)) if sample == "window" else weights(frame)
            truth = frame.win.to_numpy()
            shifts = np.stack([tree[f"shift{k}"][ix] for k in range(1, 5)])
            for name, old, new in [
                ("cyclic", ((shifts - truth) ** 2).mean(0), (tree["forecast"][ix] - truth) ** 2),
                ("joint_match", (matched["joint_match"][ix] - truth) ** 2, (tree["forecast"][ix] - truth) ** 2),
                ("soft", (matched["soft"][ix] - truth) ** 2, (tree["forecast"][ix] - truth) ** 2),
                ("neural", (baseline[ix] - truth) ** 2, (net[ix] - truth) ** 2),
            ]:
                delta = old - new
                stats = {}
                for k in ["series", "map"]:
                    omitted = []
                    for group in frame[k].unique():
                        keep = frame[k].to_numpy() != group
                        omitted.append(np.average(delta[keep], weights=w[keep]))
                    stats[k + "_min"] = min(omitted)
                    stats[k + "_max"] = max(omitted)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        control=name,
                        windows=len(ix),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, delta),
                        **stats,
                    )
                )
    table = pd.DataFrame(rows)
    check = pd.read_csv(DEST / "gapshifts.csv")
    for row in check[check.task == "win"].itertuples():
        sample = "window" if row.sample == "window" else "after0"
        rec = table[(table.split == row.split) & (table["sample"] == sample) & (table.control == "cyclic")]
        assert len(rec) == 1
        np.testing.assert_allclose(rec.gain.to_numpy(), row.gain, atol=1e-10)
    table.to_csv(DEST / "gapsensitivity.csv", index=False)
    print(
        table[(table.split == "maps") & (table.control.isin(["cyclic", "joint_match"]))].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Decompose the separation score by observed changes in the most separated player."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights
from widest15 import distribution, targets


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    t = targets(d, h, r)[:n, 0]
    now = distribution(r[:n, -1, :, 0], np.ones(n, bool))
    source = pd.read_csv(DEST / "widest.csv")
    rows = []
    for split in ("teams", "maps"):
        for j, horizon in enumerate((5, 10)):
            p = np.load(DEST / f"widest-{split}-{horizon}-local.npz")
            truth = t[:, j]
            linked = truth[:, :, 5] < 0.5
            retained = (now[:, :, :5] * truth[:, :, :5]).sum(2) > 0
            groups = dict(same=linked & retained, switch=linked & ~retained, missing=~linked)
            assert (sum(groups.values()) == 1).all()
            for sample, frame in dict(first=first, window=dev[q]).items():
                ix = dev.index.get_indexer(frame.index)
                w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
                for control in ("static", "peer"):
                    old = ((p[control][ix] - truth[ix]) ** 2).sum(2)
                    new = ((p["moving"][ix] - truth[ix]) ** 2).sum(2)
                    for name, m in groups.items():
                        ref = (old * m[ix]).mean(1)
                        val = (new * m[ix]).mean(1)
                        rows.append(
                            dict(
                                split=split,
                                sample=sample,
                                horizon=horizon,
                                control=control,
                                group=name,
                                teams=m[ix].sum(),
                                mass=w @ m[ix].mean(1),
                                reference=w @ ref,
                                brier=w @ val,
                                **interval(frame, w, ref - val),
                            )
                        )
                    ref = source[
                        (source.split == split)
                        & (source["sample"] == sample)
                        & (source.horizon == horizon)
                        & (source.control == control)
                    ]
                    assert len(ref) == 1
                    for k in ("reference", "brier", "gain"):
                        np.testing.assert_allclose(sum(row[k] for row in rows[-3:]), ref[k].iloc[0], atol=1e-10)
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "wideswitch.csv", index=False)
    print(report[(report.control == "static") & (report.horizon == 10)].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

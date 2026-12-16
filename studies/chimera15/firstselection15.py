"""Locate the selection effect by current roster and training population."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstcomplete15 import tick_labels
from firstout15 import labels
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, _, _ = development()
    prev, _ = windows(d, h)
    old, _ = labels(h, prev)
    full, _ = tick_labels(h)
    event = full[:n, 10] == 0
    side = full[:n, :5].sum(1)
    counts = (h[:n, -1, :, 5] > 0).reshape(n, 2, 5).sum(2)
    last = counts.min(1) == 1
    five = counts.min(1) == 5
    other = ~(last | five)
    groups = dict(all=np.ones(n, bool), last=last, middle=other, five=five)
    linked = old[:n].sum(1) > 0
    common = np.zeros(n)
    common[event] = weights(dev[event])
    rows = []
    for suffix in ("", "maps"):
        v = np.load(DEST / f"firstrefit{suffix}-local-which_side.npz")
        # Partition using current counts only. Use complete training only when at least one side has one player.
        hybrid = np.where(last, v["full"], v["linked"])
        for group, mask in groups.items():
            ix = event & mask
            frame = dev[ix]
            w = weights(frame)
            pred = {"linked": v["linked"], "full": v["full"], "hybrid": hybrid}
            y = side[ix]
            smaller = counts[ix, 0] < counts[ix, 1]
            unequal = counts[ix, 0] != counts[ix, 1]
            for ctrl, key in [("linked", "full"), ("full", "hybrid")] if group == "all" else [("linked", "full")]:
                oldp, newp = pred[ctrl][ix], pred[key][ix]
                before, after = (oldp - y) ** 2, (newp - y) ** 2
                rows.append(
                    dict(
                        split=suffix or "teams",
                        group=group,
                        control=ctrl,
                        recipe=key,
                        events=len(frame),
                        contribution=common[ix] @ (before - after),
                        share=common[ix].sum(),
                        unlinked=(~linked[ix]).sum(),
                        unlinked_weight=w @ (~linked[ix]),
                        unequal=unequal.sum(),
                        smaller_first_mass=w @ (unequal * np.where(smaller, y, 1 - y)),
                        unequal_weight=w @ unequal,
                        reference=w @ before,
                        brier=w @ after,
                        **interval(frame, w, before - after),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "firstselection.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()

"""Include round endings in fixed horizon evaluation of the first roster exit."""

import numpy as np
import pandas as pd
from firstout15 import labels
from firsttrees15 import score
from revision15 import windows
from swing15 import DEST, load_forecasts


def tick_labels(h, seconds=10):
    data = np.load(DEST / "firsttick_local.npy")
    ticks = data[:, :10]
    assert len(ticks) == len(h) and (ticks <= data[:, 10:]).all()
    alive = h[:, -1, :, 5] > 0
    valid = ((ticks == 0) == ~alive).all(1)
    good = (ticks > 0) & (ticks <= 64 * seconds)
    earliest = np.where(good, ticks, 10**8).min(1)
    first = ticks == earliest[:, None]
    t = np.zeros((len(h), 11), np.float32)
    t[:, :10] = first / first.sum(1, keepdims=True).clip(min=1)
    t[:, 10] = ~first.any(1)
    t[~valid] = 0
    return t, data[:, 10]


def main():
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    old, _ = labels(h, prev)
    t, end = tick_labels(h)
    known = old.sum(1) > 0
    valid = t.sum(1) > 0
    # An exact first exit should be among those first detected at half-second resolution.
    overlap = valid & known
    mismatch = overlap & ((old * t).sum(1) == 0)
    assert not mismatch.any(), int(mismatch.sum())
    rows = []
    for group, mask in dict(
        all=np.ones(len(d), bool), quiet=groups["quiet"], linked=known, unlinked=~known, ending=end <= 640
    ).items():
        mask = mask[:n]
        ix = valid[:n] & mask
        yes = ix & (t[:n, 10] == 0)
        rows.append(
            dict(
                group=group,
                windows=mask.sum(),
                excluded=(mask & ~valid[:n]).sum(),
                events=yes.sum(),
                ties=((t[:n, :10][ix] > 0).sum(1) > 1).sum(),
                ended=(ix & (end[:n] <= 640)).sum(),
                linked=(ix & known[:n]).sum(),
                different=(ix & known[:n] & (np.abs(old[:n] - t[:n]).sum(1) > 1e-5)).sum(),
            )
        )
    audit = pd.DataFrame(rows)
    print(audit.to_string(index=False))
    audit.to_csv(DEST / "firstcomplete_audit.csv", index=False)

    def models(suffix):
        pred = {
            key: np.load(DEST / f"firstout{suffix}-local-{key}.npy").astype(float)
            for key in ("directtree", "routetree", "moving", "direct")
        }
        return pred, [("directtree", "routetree"), ("direct", "moving"), ("routetree", "moving")]

    score(dev, h, groups, t[:n], custom=models, report="firstcomplete.csv")


if __name__ == "__main__":
    main()

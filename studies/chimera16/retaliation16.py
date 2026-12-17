"""Evaluate future directed damage following recent damage to self or a teammate."""

import sys

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    _, truth = outcomes(d, h)
    n = len(dev)
    y = truth[:n]
    recent = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    side = np.arange(10) // 5
    recent &= side[:, None] != side
    hurt = recent.transpose(0, 2, 1)
    ally = hurt.any(1, keepdims=True) & ~hurt
    groups = dict(self_hit=hurt, ally_only=ally, neither=~(hurt | ally))
    assert np.all(sum(g.astype(int) for g in groups.values()) == 1)
    chrono = "--chronology" in sys.argv
    profile = "chronology" if chrono else "spatial"
    if "--recent" in sys.argv:
        profile = "recent"
    rows = []
    for split in ("teams", "maps"):
        bank = np.load(OUT / f"{profile}-{split}-events.npz")
        p = bank["person"].mean(0, dtype=float)
        for key, label in [
            ("event", "current" if chrono or profile == "recent" else "no_geometry"),
            ("peer", "mean_past" if chrono else ("rotated_hits" if profile == "recent" else "rotated")),
        ]:
            q = bank[key].mean(0, dtype=float)
            for name, g in groups.items():
                mask = (y >= 0) & g
                count = mask.sum((1, 2))
                use = count > 0
                frame = dev[use]
                w = weights(frame)

                def mean(x, mask=mask, use=use, count=count):
                    return (x * mask).sum((1, 2))[use] / count[use]

                loss = mean((p - y) ** 2)
                prior = mean((q - y) ** 2)
                rows.append(
                    dict(
                        split=split,
                        control=label,
                        group=name,
                        windows=use.sum(),
                        pairs=mask.sum(),
                        observed=w @ mean(y),
                        predicted=w @ mean(p),
                        brier=w @ loss,
                        reference=w @ prior,
                        **interval(frame, w, prior - loss),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    print(report.to_string(index=False))
    report.to_csv(OUT / f"{profile}reply.csv", index=False)


if __name__ == "__main__":
    main()

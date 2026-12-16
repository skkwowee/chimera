"""Check event calibration against a training-fold frequency on each reporting subset."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstout15 import labels
from revision15 import windows
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development

    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    t, _ = labels(h, prev)
    known = t.sum(1) > 0
    event = 1 - t[:, 10].astype(float)
    rows = []
    for suffix in ("", "maps"):
        for group, mask in (("all", known), ("quiet", known & groups["quiet"])):
            ref = np.full(n, np.nan)
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[~same[tr] & mask[tr]]
                    test = te[same[te]] if name else te
                    ref[test] = np.average(event[train], weights=round_weights(d.iloc[train]))
            assert np.isfinite(ref).all()
            ix = mask[:n]
            w = weights(dev[ix])
            y = event[:n][ix]
            old = (ref[ix] - y) ** 2
            for key in ("statetree", "directtree", "routetree"):
                p = 1 - np.load(DEST / f"firstout{suffix}-local-{key}.npy")[ix, 10]
                new = (p - y) ** 2
                rows.append(
                    dict(
                        split=suffix or "teams",
                        group=group,
                        recipe=key,
                        observed=w @ y,
                        predicted=w @ p,
                        frequency=w @ ref[ix],
                        reference=w @ old,
                        brier=w @ new,
                        **interval(dev[ix], w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "firstbase.csv", index=False)
    print(table.query("recipe=='routetree'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

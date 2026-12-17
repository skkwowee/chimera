"""Check frequency and out-of-fold value of observed alignment switches."""

import numpy as np
import pandas as pd
from firstrike16 import angles
from handover16 import eligible, target
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    r, t = eligible(h)
    y = target(h, r, t)
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)

    def top(k):
        aim = angles(h[:, k])[1] * valid
        return np.where(aim.max(2) > 0.1, aim.argmax(2), -1)

    old, now = top(-2), top(-1)
    count = ((old[r] == t[:, None]) & (now[r] >= 0) & (now[r] != old[r])).sum(1)
    switched = count > 0
    assert (len(r), y.sum(), count.sum(), switched.sum(), y[switched].sum()) == (90500, 3447, 7813, 7403, 429)
    rows = []
    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"handover-{split}-local.npz"))
        for name, mask in (("all", count >= 0), ("switch", switched), ("other", ~switched)):
            frame = dev.iloc[r[mask]]
            w = weights(frame)
            p = data["actual"][mask]
            b = (p - y[mask]) ** 2
            for ref in ("base", "rotated"):
                a = (data[ref][mask] - y[mask]) ** 2
                rows.append(
                    dict(
                        split=split,
                        group=name,
                        control=ref,
                        slots=mask.sum(),
                        hits=y[mask].sum(),
                        reference=w @ a,
                        **score(p, y[mask], w),
                        **interval(frame, w, a - b),
                    )
                )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(
        table[["split", "group", "control", "reference", "brier", "gain", "lower", "upper", "improved", "ece"]]
        .round(7)
        .to_string(index=False)
    )
    table.to_csv(OUT / "handover.csv", index=False)


if __name__ == "__main__":
    main()

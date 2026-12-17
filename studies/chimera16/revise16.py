"""Describe five-second forecast revisions around recorded teammate follow-ups."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, windows

# isort: split
from firstweight15 import interval
from swing15 import weights


def events(a):
    ids = np.arange(10)
    mate = ((ids[:, None] // 5 == ids[None, :] // 5) & (ids[:, None] != ids[None, :])).astype(np.float32)
    follow = np.zeros_like(a, dtype=bool)
    for t in range(1, a.shape[1]):
        past = a[:, max(0, t - 4) : t].any(1).transpose(0, 2, 1)
        follow[:, t] = a[:, t].astype(bool) & ((mate @ past.astype(np.float32)) > 0)
    return follow


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    a = np.load(DEST / "contact_local.npy", mmap_mode="r")[: len(dev), -10:]
    follow = events(a)
    assert not follow[:, 0].any() and not (follow & ~a.astype(bool)).any()
    np.testing.assert_array_equal(events(a[:, :6]), follow[:, :6])
    activity = a.any((1, 2, 3))
    linked = g["linked"]
    has = follow.any((1, 2, 3))
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        ix = np.flatnonzero(linked)
        # Local output is descriptive only. Every participant shares the same round revision.
        table = pd.DataFrame(dict(window=ix, previous=p[prev[ix]], current=p[ix], change=p[ix] - p[prev[ix]]))
        for slot in range(10):
            table[f"out_{slot}"] = a[ix, :, slot, :].sum((1, 2))
            table[f"in_{slot}"] = a[ix, :, :, slot].sum((1, 2))
            table[f"follow_{slot}"] = follow[ix, :, slot, :].sum((1, 2))
        table.to_csv(OUT / f"revise-{split}-local.csv", index=False)
        for state in ("stable", "changed"):
            for group, mask in dict(follow=has, other=activity & ~has, none=~activity).items():
                take = g[state] & mask
                if not take.any():
                    continue
                frame = dev[take]
                if frame.series.nunique() != 16:
                    print("Insufficient series", state, group, len(frame))
                    continue
                w = weights(frame)
                y = frame.win.to_numpy()
                old = p[prev[take]]
                new = p[take]
                rows.append(
                    dict(
                        split=split,
                        state=state,
                        group=group,
                        windows=len(y),
                        mean_abs=w @ abs(new - old),
                        prior=w @ (old - y) ** 2,
                        current=w @ (new - y) ** 2,
                        **interval(frame, w, (old - y) ** 2 - (new - y) ** 2),
                    )
                )
    report = pd.DataFrame(rows)
    np.testing.assert_allclose(report.prior - report.current, report.gain, atol=1e-10)
    print(report.to_string(index=False))
    report.to_csv(OUT / "revise.csv", index=False)


if __name__ == "__main__":
    main()

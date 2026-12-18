"""First elimination timing after ordered damage links in the prior two seconds.

Orient each live pair by the most recent directed damage. Repetition and
retaliation require two different 32-tick bins. Reciprocal damage in
the latest bin is unordered and excluded. Count all qualifying pairs.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:] > 0
    stamp = np.arange(4)[None, :, None, None]
    recent = np.where(past, stamp, -1).max(1)
    r, a, b = np.where((recent > recent.swapaxes(1, 2)) & live[:, :, None] & live[:, None, :])
    latest = recent[r, a, b]
    forward = past[r, :, a, b]
    reverse = past[r, :, b, a]
    prior = np.where((forward | reverse) & (np.arange(4) < latest[:, None]), np.arange(4), -1).max(1)
    j = np.arange(len(r))
    repeat = forward[j, prior]
    back = reverse[j, prior]
    pattern = np.select(
        [prior < 0, repeat & back, repeat, back], ["single", "ambiguous", "repeat", "retaliate"], default="invalid"
    )
    assert not (pattern == "invalid").any()
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    v = view[r, a, b]
    u = view[r, b, a]
    with np.load(OUT / "outcomes-local.npz") as data:
        death = data["when"][:n]
        who = data["who"][:n]
    ticks = np.where(death > 0, death, 999)
    victim = ticks.argmin(1)
    first = ticks.min(1)
    unique = (ticks == first[:, None]).sum(1) == 1
    source = who[r, victim[r]]
    continuation = (victim[r] == b) & (source == a) & unique[r]
    retaliation = (victim[r] == a) & (source == b) & unique[r]
    rows = []
    for age, group in (("all", latest >= 0), ("fresh", latest == 3), ("older", latest < 3)):
        for vis, mask in (
            ("all", group),
            ("mutual", group & v & u),
            ("hidden", group & ~v & ~u),
            ("source_only", group & v & ~u),
            ("recipient_only", group & ~v & u),
        ):
            for kind in ("all", "single", "repeat", "retaliate", "ambiguous"):
                selected = mask if kind == "all" else mask & (pattern == kind)
                if not selected.any():
                    continue
                for seconds in (0.5, 1, 2, 5):
                    event = (first[r] <= seconds * 64) & unique[r]
                    rows.append(
                        dict(
                            age=age,
                            visibility=vis,
                            pattern=kind,
                            seconds=seconds,
                            pairs=selected.sum(),
                            windows=np.unique(r[selected]).size,
                            series=dev.series.iloc[r[selected]].nunique(),
                            source_hp=h[r[selected], -1, a[selected], 5].mean(),
                            recipient_hp=h[r[selected], -1, b[selected], 5].mean(),
                            first_loss=event[selected].sum(),
                            same=(event & continuation & selected).sum(),
                            reverse=(event & retaliation & selected).sum(),
                            same_rate=(event & continuation)[selected].mean(),
                            reverse_rate=(event & retaliation)[selected].mean(),
                        )
                    )
    t = pd.DataFrame(rows)
    assert (t.same + t.reverse <= t.first_loss).all()
    print(
        t[
            (t.seconds == 1)
            & (t.age != "older")
            & ((t.visibility == "all") | ((t.age == "fresh") & (t.pattern == "all")))
        ]
        .round(3)
        .to_string(index=False)
    )
    t.to_csv(OUT / "retaliate.csv", index=False)


if __name__ == "__main__":
    main()

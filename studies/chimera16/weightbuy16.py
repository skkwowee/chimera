"""Describe equal-series clock shifts by T minus CT gear per living player.

Opening is freeze end, later is two seconds after, cutoff includes equipment
spent and recovered by survivors. These are held values, not purchase totals.
Positive gain means lower Brier. Contributions retain full evaluation weights.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def gear(hp, value):
    live = (hp > 0).reshape(-1, 2, 5)
    count = live.sum(2)
    assert (count > 0).all()
    mean = (value.reshape(-1, 2, 5) * live).sum(2) / count
    return mean[:, 0] - mean[:, 1], count[:, 0] == count[:, 1]


def main():
    d = load_forecasts()[0]
    n = len(d)
    frame, h, _, _ = development()
    keys = ["series", "demo", "round"]
    assert d[keys + ["seconds", "win"]].equals(frame.iloc[:n][keys + ["seconds", "win"]])
    x = h[:n, -1]
    pre = x[:, 0, 13] == 0
    current, even = gear(x[:, :, 5], x[:, :, 7])
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n]
    opening, _ = gear(f[:, 0, :, 0], f[:, 0, :, 2])
    later, _ = gear(f[:, 1, :, 0], f[:, 1, :, 2])
    y = d.win.to_numpy()
    w = weights(d)
    rows = []
    reference = pd.read_csv(OUT / "clockweights.csv")
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        with np.load(OUT / f"clockweights-{split}-local.npz") as z:
            p = np.clip(ref + 0.5 * (z["series"][1] - z["window"][1]), 0, 1)
        gain = (y - ref) ** 2 - (y - p) ** 2
        np.testing.assert_array_equal(ref[~pre], p[~pre])
        np.testing.assert_allclose(
            w @ gain, reference.query("split==@split and fit=='series' and mode=='shift'").gain.iloc[0], atol=1e-10
        )
        for threshold in (1000, 500):

            def groups(a, threshold=threshold):
                return np.select([a >= threshold, a <= -threshold], ["T", "CT"], default="close")

            op = groups(opening)
            now = groups(current)
            for label, bucket in dict(
                opening=op, later=groups(later), cutoff=now, transition=np.char.add(np.char.add(op, "_"), now)
            ).items():
                for scope, use in [("pre", pre), ("equal_alive", pre & even)]:
                    for group in np.unique(bucket[use]):
                        m = use & (bucket == group)
                        s = d[m]
                        mass = w[m].sum()
                        win, old, new, g = np.average(np.stack([y, ref, p, gain])[:, m], axis=1, weights=w[m])
                        rows.append(
                            dict(
                                split=split,
                                threshold=threshold,
                                phase=label,
                                scope=scope,
                                advantage=group,
                                windows=len(s),
                                rounds=len(s.drop_duplicates(keys)),
                                series=s.series.nunique(),
                                mass=mass,
                                t_win=win,
                                clock=old,
                                shifted=new,
                                gain=g,
                                contribution=mass * g,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "weightbuy.csv", index=False)


if __name__ == "__main__":
    main()

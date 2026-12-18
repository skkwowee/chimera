"""Check onset IDs and event clocks against the independent sound bin cache."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    data = np.load(OUT / "demosound-local.npz")
    events = data["events"][:, :, :, 1]
    on = np.zeros((len(d), 10, 5))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        on[ix] = np.load(OUT / "pulse_local" / f"{series}_{demo}.npz")["onset"]
    r, s = np.where(on[:, :, 0] > 0)
    lag = on[r, s, 0].astype(int)
    assert ((lag >= 33) & (lag <= 128)).all()
    ev = events[r, 7 - lag // 32, s]
    assert (ev[:, 0] > 0).all()
    assert (ev[:, 1] <= lag % 32).all()
    same = ev[:, 1] == lag % 32
    np.testing.assert_allclose(ev[same, 2:], on[r[same], s[same], 1:])
    rows = []
    for name, subset in [("scored", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)]:
        mask = subset[r]
        rows.append(
            dict(
                sample=name,
                windows=subset.sum(),
                missing=(subset & ~data["available"]).sum(),
                onsets=mask.sum(),
                latest=(mask & same).sum(),
                at_cut_alive=(h[r[mask], -1, s[mask], 5] > 0).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "pulsecheck.csv", index=False)


if __name__ == "__main__":
    main()

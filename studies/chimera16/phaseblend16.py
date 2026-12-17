"""Use the postplant specialist only after the observed plant and verify phase contributions."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    post = h[: len(dev), -1, 0, 13] > 0
    w = weights(dev)
    y = dev.win.to_numpy(dtype=float)
    rows = []
    for split in ("teams", "maps"):
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        zone = np.load(OUT / f"zoneodds-{split}-local.npz")
        after = np.load(OUT / f"converge-{split}-local.npz")
        np.testing.assert_array_equal(after["base"], inc)
        for before in ("incumbent", "team", "plant"):
            b = inc if before == "incumbent" else zone[before]
            np.testing.assert_array_equal(b[post], inc[post])
            for k in ("event", "person", "peer"):
                p = np.where(post, after["mix_" + k], b)
                loss = (p - y) ** 2
                delta = (inc - y) ** 2 - loss
                gains = pd.Series(w * delta).groupby(dev.series.to_numpy()).sum()
                mass = pd.Series(w).groupby(dev.series.to_numpy()).sum()
                leaveout = (gains.sum() - gains) / (1 - mass)
                rows.append(
                    dict(
                        split=split,
                        before=before,
                        after=k,
                        reference=w @ ((inc - y) ** 2),
                        pre_gain=w[~post] @ delta[~post],
                        post_gain=w[post] @ delta[post],
                        min_leaveout=leaveout.min(),
                        max_leaveout=leaveout.max(),
                        **score(p, y, w),
                        **interval(dev, w, delta),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.gain, t.pre_gain + t.post_gain, atol=1e-12)
    np.testing.assert_allclose(t.gain, t.reference - t.brier, atol=1e-12)
    t.to_csv(OUT / "phaseblend.csv", index=False)
    print(
        t[t.after == "event"][
            ["split", "before", "brier", "gain", "lower", "upper", "improved", "ece", "min_leaveout", "post_gain"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

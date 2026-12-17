"""Compare untouched input predictions after sequence dropout versus ordinary fitting."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    rows = []
    for split in ("teams", "maps"):
        base, drop = [np.load(OUT / f"{name}-{split}-local.npz") for name in ("tenmask", "tendrop")]
        ix = base["ix"]
        np.testing.assert_array_equal(ix, drop["ix"])
        frame = dev.iloc[ix]
        y = frame.win.to_numpy(float)
        w = weights(frame)
        q = drop["p"][:, :, -1].mean(0, dtype=float)
        ref = base["p"][:, :, -1].mean(0, dtype=float)
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][ix]
        for key, p in [("standard", ref), ("incumbent", inc)]:
            old = (p - y) ** 2
            rows.append(
                dict(
                    split=split,
                    control=key,
                    reference=w @ old,
                    **score(q, y, w),
                    **interval(frame, w, old - (q - y) ** 2),
                )
            )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(6).to_string(index=False))
    t.to_csv(OUT / "dropcompare.csv", index=False)


if __name__ == "__main__":
    main()

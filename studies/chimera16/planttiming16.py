"""Retrospective attribution of winner score gains to event timing. Never select forecasts this way."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts

# isort: split
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    delay = np.load(OUT / "objective-labels-local.npy")[: len(dev), :, 0].max(1)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantvalue-{split}-local.npz")
        ix = cache["ix"]
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        _, real, _, avg, diff = cache["pred"].T
        p = base.copy()
        p[ix] = np.clip(base[ix] + (real - avg) * diff, 0, 1)
        gain = (base - y) ** 2 - (p - y) ** 2
        assigned = np.zeros(len(dev), bool)
        for second in range(6):
            mask = delay[ix] == 0 if second == 0 else ((second - 1) * 64 < delay[ix]) & (delay[ix] <= second * 64)
            j = ix[mask]
            assert not assigned[j].any()
            assigned[j] = True
            q = w[j] / w[j].sum()
            rows.append(
                dict(
                    split=split,
                    plant_by_second=second,
                    windows=len(j),
                    mass=w[j].sum(),
                    observed=q @ y[j],
                    baseline=q @ base[j],
                    adjusted=q @ p[j],
                    contribution=w[j] @ gain[j],
                )
            )
        assert assigned.sum() == len(ix)
        np.testing.assert_allclose(sum(row["contribution"] for row in rows[-6:]), w @ gain, atol=1e-12)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "planttiming.csv", index=False)
    print(t.round(7).to_string(index=False))


if __name__ == "__main__":
    main()

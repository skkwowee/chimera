"""Where does the team-held utility ablation actually change forecasts?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    _, h, _, _ = development()
    live = h[:n, -1, :, 5] > 0
    held = (np.load(OUT / "readystate-local.npy")[:n, -1, :, 0] == 2) & live
    side = held.reshape(n, 2, 5).any(2)
    group = side[:, 0].astype(int) + 2 * side[:, 1]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        full = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        reduced = np.load(OUT / f"readyparts-{split}-local.npz")["without_utility"]
        a, b = [np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1) for q in (reduced, full)]
        shift = b - a
        gain = (a - y) ** 2 - (b - y) ** 2
        for k, label in enumerate(("neither", "T", "CT", "both")):
            mask = group == k
            u = w[mask] / w[mask].sum()
            rows.append(
                dict(
                    split=split,
                    utility=label,
                    windows=mask.sum(),
                    weight=w[mask].sum(),
                    mean_t_shift=u @ shift[mask],
                    mean_abs_shift=u @ abs(shift[mask]),
                    gain_share=w[mask] @ gain[mask],
                    gain_within=u @ gain[mask],
                )
            )
        np.testing.assert_allclose(
            sum(row["gain_share"] for row in rows if row["split"] == split), w @ gain, atol=1e-12
        )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "utilityshift.csv", index=False)


if __name__ == "__main__":
    main()

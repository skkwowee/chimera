"""Does the early projected hit signal add to the support forecast?"""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid, 192)
    rows = []
    for split in ("teams", "maps"):
        incumbent = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        support = np.load(OUT / f"covervalue-{split}-support-local.npz")["change"].sum(1)
        base = np.clip(incumbent + support, 0, 1)
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][:, :100].reshape(n, 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - incumbent[:, None]
        start = np.load(OUT / f"projecthit-early-{split}-local.npz")
        late = np.load(OUT / f"projecthit-late-{split}-local.npz")["speed"][:, :50]
        old = start["speed"][:, :50]
        for mode in ("forward", "reverse"):
            raw = start[mode][:, :50]
            for key, size in (("all", 0), ("fixed_rate", 50), ("fixed_side", 25)):
                p = raw
                if size:
                    mass = old.reshape(n, -1, size).sum(2, keepdims=True)
                    b = raw.reshape(n, -1, size)
                    p = (b * mass / b.sum(2, keepdims=True).clip(min=1e-30)).reshape(n, 50)
                    np.testing.assert_allclose(p.reshape(n, -1, size).sum(2, keepdims=True), mass, atol=1e-10)
                delta = p - old
                change = ((delta - delta.sum(1, keepdims=True) * late) * effect).sum(1)
                forecast = np.clip(base + change, 0, 1)
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        control=key,
                        **score(forecast, y, w),
                        **interval(dev, w, (base - y) ** 2 - (forecast - y) ** 2),
                    )
                )
    table = pd.DataFrame(rows)
    print(
        table[["split", "mode", "control", "brier", "ece", "gain", "lower", "upper", "improved"]].to_string(index=False)
    )
    table.to_csv(OUT / "projectmix.csv", index=False)


if __name__ == "__main__":
    main()

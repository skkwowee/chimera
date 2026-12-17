"""Separate movement from stationary carrier windows and check full-sample winner scores."""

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
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantvalue-{split}-local.npz")
        ix = cache["ix"]
        slot = inv[ix, -1, :5, 0].argmax(1)
        step = np.linalg.norm(h[ix, -1, slot, :3] - h[ix, -2, slot, :3], axis=1)
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        _, real, peer, avg, diff = cache["pred"].T
        y = dev.win.to_numpy(dtype=float)
        for key, assigned in [("actual", real), ("rotated", peer)]:
            p = base.copy()
            p[ix] = np.clip(base[ix] + (assigned - avg) * diff, 0, 1)
            for name, j in dict(all=np.arange(len(dev)), moving=ix[step > 20], slow=ix[step <= 20]).items():
                d = dev.iloc[j]
                w = weights(d)
                old = (base[j] - y[j]) ** 2
                new = (p[j] - y[j]) ** 2
                rows.append(
                    dict(
                        split=split,
                        assignment=key,
                        sample=name,
                        n=len(j),
                        reference=w @ old,
                        base_ece=score(base[j], y[j], w)["ece"],
                        **score(p[j], y[j], w),
                        **interval(d, w, old - new),
                    )
                )
    t = pd.DataFrame(rows)
    assert len(t) == 12
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    t.to_csv(OUT / "carrieraudit.csv", index=False)
    print(
        t[
            [
                "split",
                "assignment",
                "sample",
                "n",
                "reference",
                "brier",
                "gain",
                "lower",
                "upper",
                "improved",
                "base_ece",
                "ece",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

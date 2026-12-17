"""Contrast at-cut model adjustments with the next observed forecast revision."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, groups = windows(dev, h)
    rows = []
    for split in ("teams", "maps"):
        base = np.load(OUT / f"order-{split}-local.npz")["behavior"]
        change = np.load(OUT / f"readychange-{split}-local.npy").sum(1)
        adjust = {"held": np.clip(base + change, 0, 1) - base}
        for key in ("equal", "product"):
            stored = np.load(OUT / f"triad-{split}-{key}-local.npz")
            delta = stored["players"].sum(1) + stored["clipping"]
            np.testing.assert_allclose(base + delta, stored["pred"], atol=1e-12)
            adjust[key] = delta
        for group in ("linked", "stable", "changed"):
            after = np.where(groups[group])[0]
            before = prev[after]
            assert (before >= 0).all()
            revision = base[after] - base[before]
            for name, delta in adjust.items():
                a = delta[before]
                for cutoff in (1e-8, 0.001, 0.005):
                    ok = (abs(a) >= cutoff) & (abs(revision) > 1e-8)
                    if not ok.any():
                        continue
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            recipe=name,
                            min_shift=cutoff,
                            eligible=len(after),
                            windows=ok.sum(),
                            opposite=(a[ok] * revision[ok] < 0).sum(),
                            opposite_rate=(a[ok] * revision[ok] < 0).mean(),
                            mean_abs_shift=abs(a[ok]).mean(),
                            mean_abs_revision=abs(revision[ok]).mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table[(table.split == "maps") & (table.group == "linked")].to_string(index=False))
    table.to_csv(OUT / "creditrevision.csv", index=False)


if __name__ == "__main__":
    main()

"""Does projection improve direction conditional on a unique first-damaging side?
Normalize two separate logistic scores for direction. Retrospective subset
only. Independent side scores need not sum to a calibrated contact probability.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        t = np.where((g > 0) & (g <= 192), g, 193).reshape(len(r), 2, -1).min(2)
        valid = t[:, 0] != t[:, 1]
        for scope, mask in [
            ("direction", valid),
            ("delayed", valid & (t.min(1) >= 32)),
            ("contact", np.ones(len(r), bool)),
        ]:
            series = d.series.to_numpy()[r[mask]]
            y = valid[mask] if scope == "contact" else t[mask, 0] < t[mask, 1]
            for key in ["state", "reverse", "forward", "forward_gap"]:
                p = z[key][mask]
                q = p.sum(1).clip(max=1) if scope == "contact" else p[:, 0] / p.sum(1)
                loss = (q - y) ** 2
                if key == "state":
                    ref = loss
                by = pd.Series(ref - loss).groupby(series).agg(["sum", "size"])
                sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        n=len(y),
                        rate=y.mean(),
                        forecast=q.mean(),
                        accuracy=((q >= 0.5) == y).mean(),
                        brier=loss.mean(),
                        gain=(ref - loss).mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdirection.csv", index=False)
    print(out[out.model.isin(["state", "forward"])].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

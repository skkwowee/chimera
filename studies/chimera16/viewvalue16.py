"""Transfer changes in the entire first-hit distribution to held-out winner forecasts."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        z = np.load(OUT / f"conversion-{split}-local.npz")["social"]
        value = z[..., 1] * effect[:, J] + z[..., 2] * effect[:, I]
        route = np.load(OUT / f"detour-{split}-local.npz")["directed"][:, :-1]
        sight = np.load(OUT / f"sight-{split}-local.npz")
        utility = np.load(OUT / f"obscure-{split}-local.npz")
        old = np.load(OUT / f"order-{split}-local.npz")
        base = old["behavior"]
        data = dict(wall=sight["wall"], rotated=sight["rotated"], **dict(utility))
        forecasts = {"base": base, "inc": old["inc"]}
        for key, q in data.items():
            change = ((q[:, :-1] - route) * value).sum(1)
            forecasts[key] = np.clip(base + change, 0, 1)
        np.savez(OUT / f"viewvalue-{split}-local.npz", **forecasts)
        for key, refs in (("wall", ["base", "rotated"]), ("both", ["base", "inc", "wall", "peer", "smoke", "flash"])):
            p = forecasts[key]
            for ref in refs:
                q = forecasts[ref]
                a, b = (q - y) ** 2, (p - y) ** 2
                high = abs(p - q) > 0.05
                rows.append(
                    dict(
                        split=split,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        large=high.sum(),
                        large_gain=w[high] @ (a - b)[high],
                        **score(p, y, w),
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(
        t[["split", "recipe", "control", "brier", "reference", "gain", "lower", "upper", "improved", "ece"]]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(OUT / "viewvalue.csv", index=False)


if __name__ == "__main__":
    main()

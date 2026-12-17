"""Test attribution reproducibility when several defenders have nonzero histories."""

import argparse

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from withdraw16 import builder

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, help="Local development row to explain")
    args = parser.parse_args()
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    inputs = builder(h)["person"]
    clock = np.load(DEST / "clock_local.npy")
    results = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"withdraw-attribution-{split}-local.npz")
        ix, phi = cache["ix"], cache["phi"]
        values = np.load(OUT / f"withdrawshap-{split}-local.npy")[:, ix].mean(0, dtype=float)
        z = inputs[ix, :, 5:, -7:]
        present = (z != 0).any((1, 3))
        count = present.sum(1)
        mean = phi.mean(0)
        np.testing.assert_allclose(mean.sum(1), values[:, 31] - values[:, 0], atol=1e-10)
        np.testing.assert_allclose(phi[:, ~present], 0, atol=1e-9)
        mag = np.abs(phi)
        first = mag.argmax(2)
        tie = (mag == mag.max(2, keepdims=True)).sum(2) > 1
        valid = (count >= 2) & ~tie.any(0)
        same = (first == first[:1]).all(0)
        for group, take in dict(multiple=valid, large=valid & (mag[0].max(1) >= 0.001)).items():
            frame = dev.iloc[ix[take]]
            w = weights(frame)
            chance = 1 / count[take].astype(float) ** 2
            observed = same[take].astype(float)
            results.append(
                dict(
                    split=split,
                    sample=group,
                    n=len(frame),
                    agreement=w @ observed,
                    uniform=w @ chance,
                    **interval(frame, w, observed - chance),
                )
            )
        if args.row is not None:
            match = np.flatnonzero(ix == args.row)
            if not len(match):
                raise ValueError("Expected a scored postplant development row")
            j = match.item()
            print(split, "T forecast with withdrawal channels masked and restored", values[j, [0, 31]])
            print("Seconds since plant", clock[ix[j], 0])
            print("Defender, outward units over 2s, T win change (percentage points), sign agreement")
            for k in range(5):
                displacement = z[j, -1, k, 0] * 800 if clock[ix[j], 0] >= 2 and h[ix[j], -1, k + 5, 5] > 0 else None
                print(
                    k + 1,
                    displacement,
                    100 * mean[j, k],
                    bool((np.sign(phi[:, j, k]) == np.sign(mean[j, k])).all()) if present[j, k] else None,
                )
    t = pd.DataFrame(results)
    print(t.round(5).to_string(index=False))
    t.to_csv(OUT / "slottrust.csv", index=False)


if __name__ == "__main__":
    main()

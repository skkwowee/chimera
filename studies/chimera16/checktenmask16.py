"""Exact Shapley values and pair interactions for ten history channels."""

import argparse
import math

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from tenmask16 import first_visits

# isort: split
from firstweight15 import interval
from swing15 import weights


def explain(q):
    masks = np.arange(1024)
    counts = np.array([int(i).bit_count() for i in masks])
    single = np.zeros((1024, 10))
    pair = np.zeros((1024, 45))
    pairs = []
    for i in range(10):
        a = 1 << i
        m = masks[(masks & a) == 0]
        weight = np.array([1 / (10 * math.comb(9, k)) for k in range(10)])[counts[m]]
        single[m, i] = -weight
        single[m + a, i] = weight
        for j in range(i + 1, 10):
            b = 1 << j
            m = masks[(masks & (a | b)) == 0]
            weight = np.array([1 / (9 * math.comb(8, k)) for k in range(9)])[counts[m]]
            col = len(pairs)
            pair[m, col] = pair[m + a + b, col] = weight
            pair[m + a, col] = pair[m + b, col] = -weight
            pairs.append((i, j))
    phi = q @ single
    np.testing.assert_allclose(phi.sum(-1), q[..., -1] - q[..., 0], atol=1e-10)
    return phi, q @ pair, np.array(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int)
    parser.add_argument("--drop", action="store_true")
    args = parser.parse_args()
    profile = "tendrop" if args.drop else "tenmask"
    summary = "dropexplain" if args.drop else "tenexplain"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    ix = first_visits(dev, h)
    frame = dev.iloc[ix]
    y = frame.win.to_numpy(float)
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"{profile}-{split}-local.npz")
        np.testing.assert_array_equal(ix, cache["ix"])
        q = cache["p"].astype(float)
        assert q.shape == (3, len(ix), 1024) and ((q >= 0) & (q <= 1)).all()
        phi, pair, pairs = explain(q)
        pool = np.load(OUT / f"rebuild-{split}-parts.npz")["pool"][ix]
        deviation = abs(q.mean(0)[:, -1] - pool).max()
        print(split, "rebuild deviation", deviation)
        if not args.drop:
            assert deviation < 0.001
        old = (q[:, :, 0].mean(0) - y) ** 2
        new = (q[:, :, -1].mean(0) - y) ** 2
        for key, v in [("player", phi), ("pair", pair)]:
            mean = v.mean(0)
            size = abs(mean)
            best = abs(v).argmax(2)
            stable = (best == best[:1]).all(0)
            same_sign = (np.sign(v) == np.sign(mean)).all(0)
            rows.append(
                dict(
                    split=split,
                    unit=key,
                    windows=len(ix),
                    top_agreement=w @ stable,
                    uniform=1 / v.shape[-1] ** 2,
                    sign_mass=(w @ (size * same_sign).sum(1)) / (w @ size.sum(1)),
                    mean_peak=w @ size.max(1),
                    reference=w @ old,
                    brier=w @ new,
                    **interval(frame, w, old - new),
                )
            )
        if args.row is not None:
            j = np.flatnonzero(ix == args.row).item()
            print("T win forecast with snapshot repeated and full history", q[:, j, [0, -1]].mean(0))
            print("Per-slot contributions in percentage points, T then CT", 100 * phi[:, j].mean(0))
            top = abs(pair[:, j].mean(0)).argmax()
            print(
                "Largest interaction, slots 1-10 and signed percentage points by seed",
                pairs[top] + 1,
                100 * pair[:, j, top],
            )
        np.savez(OUT / f"{summary}-{split}-local.npz", ix=ix, phi=phi, pair=pair, pairs=pairs)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / f"{profile}.csv", index=False)


if __name__ == "__main__":
    main()

"""Reconstruct every published carrier adjustment on the eligible development subset."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    from plantvalue16 import future_plant

    later = "--later" in sys.argv
    profile = "laterplant" if later else "plantvalue"
    if "--escort" in sys.argv:
        assert later
        profile = "reverseescort" if "--reverse" in sys.argv else "escort"
    dev, _, _ = load_forecasts()
    full, h, _, _ = development()
    n = len(dev)
    ct = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :5, 0]
    goals = (
        future_plant(full)[:n]
        if later
        else np.load(OUT / "objective-labels-local.npy")[:n, :, :1].any((1, 2)).astype(float)
    )
    mask = ct.any(1) & ((h[:n, -1, :5, 5] > 0).sum(1) >= 2) & (h[:n, -1, 0, 13] == 0)
    d = dev[mask]
    report = pd.read_csv(OUT / f"{profile}.csv")
    assert len(report) == 10 and not report.duplicated(["split", "task", "control"]).any()
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"{profile}-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], np.flatnonzero(mask))
        ctx, real, alt, avg, diff = cache["pred"].T
        for v in (ctx, real, alt, avg):
            assert ((v >= 0) & (v <= 1)).all()
        assert (abs(diff) <= 1).all()
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][mask].astype(float)
        for row in report[report.split == split].itertuples():
            assert row.windows == len(d)
            if row.task == "plant":
                old = dict(context=ctx, rotated=alt, average=avg)[row.control]
                new = real
                y = goals[mask]
            else:
                old = base
                a = real if row.task == "win" else alt
                new = np.clip(base + a * diff - avg * diff, 0, 1)
                y = d.win.to_numpy()

            def brier(p, y=y):
                return (
                    d.assign(error=(p - y) ** 2)
                    .groupby(["series", "demo", "round"])
                    .error.mean()
                    .groupby(level=0)
                    .mean()
                    .mean()
                )

            np.testing.assert_allclose(
                [brier(old), brier(new), brier(old) - brier(new)], [row.reference, row.brier, row.gain], atol=1e-10
            )
        print(split, "verified", len(d), "windows")


if __name__ == "__main__":
    main()

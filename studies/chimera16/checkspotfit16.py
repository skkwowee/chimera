"""Verify transferred winner comparisons, mask support and reciprocal-link sample size."""

import sys

import numpy as np
import pandas as pd
from cuecheck16 import devlinks
from history16 import DEST, OUT, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    links = devlinks(dev)[:, -1]
    seen = links.any(1)
    both = seen & links.any(2)
    reciprocal = (links & links.transpose(0, 2, 1)).any(1)
    assert not (reciprocal & ~both).any()
    print(
        "Exposed, any return, same return, differing windows",
        seen.sum(),
        both.sum(),
        reciprocal.sum(),
        (both != reciprocal).any(1).sum(),
    )
    generic = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n, -1, :, 0].any(1)
    history = "--history" in sys.argv
    cover = "--spothelp" in sys.argv
    profile = "spothelp" if cover else "spotpast" if history else "spotfit"
    recent = devlinks(dev)[:, -5:].any((1, 2, 3))
    report = pd.read_csv(OUT / f"{profile}.csv")
    assert (
        len(report) == (34 if history or cover else 54) and not report.duplicated(["split", "recipe", "control"]).any()
    )

    def score(p):
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        return (
            dev.assign(error=(dev.win - p) ** 2)
            .groupby(["series", "demo", "round"])
            .error.mean()
            .groupby(level=0)
            .mean()
            .mean()
        )

    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"{profile}-{split}-local.npz"))
        if history or cover:
            np.testing.assert_array_equal(data["timing"], np.load(OUT / f"spotfit-{split}-local.npz")["timing"])
        previous = pd.read_csv(OUT / "spotblend.csv")
        row = previous[
            (previous.split == split)
            & (previous.start == "phase")
            & (previous.adjustment == "both")
            & (previous.control == "previous")
        ].iloc[0]
        scores = {key: score(p) for key, p in data.items()}
        np.testing.assert_allclose([scores["phase"], scores["fixed"]], [row.reference, row.brier], atol=1e-12, rtol=0)
        for r in report[report.split == split].itertuples():
            mask = generic if r.recipe == "flag" else seen.any(1)
            if history:
                mask = {"timing": seen.any(1), "residual": generic, "expired": recent}.get(r.recipe, recent | generic)
            np.testing.assert_array_equal(data[r.recipe][~mask], data["phase"][~mask])
            assert (data[r.recipe] != data["phase"]).sum() == r.changed
            np.testing.assert_allclose(
                [scores[r.control], scores[r.recipe]], [r.reference, r.brier], atol=1e-12, rtol=0
            )
        print("Verified", split)


if __name__ == "__main__":
    main()

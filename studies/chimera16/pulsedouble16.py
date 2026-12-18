"""Two near-simultaneous enemy footstep onsets with distinct bearings."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def wrap(v):
    return (v + 180) % 360 - 180


def main():
    dev = load_forecasts()[0]
    links = []
    for (series, demo), ix in dev.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            on = z["onset"]
            pose = z["pose"]
            assert len(ix) == len(on)
        i, j = np.triu_indices(10, 1)
        r, k = np.where(
            (on[:, i, 0] > 0) & (on[:, j, 0] > 0) & (i // 5 == j // 5) & (abs(on[:, i, 0] - on[:, j, 0]) <= 16)
        )
        for row, m in zip(r, k, strict=True):
            first, second = sorted((i[m], j[m]), key=lambda a: -on[row, a, 0])
            for a in range(10):
                if a // 5 == first // 5:
                    continue
                p = pose[row, first, :, a]
                if not (p[:, 0] > 0).all():
                    continue
                sources = on[row, [first, second]]
                delta = sources[:, 2:] - p[1, 1:4]
                if (np.linalg.norm(delta, axis=1) > sources[:, 1]).any():
                    continue
                theta = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
                gap = abs(wrap(theta[0] - theta[1]))
                if not 30 <= gap <= 150:
                    continue
                err = abs(wrap(theta[None, :] - p[:, 4, None]))
                if abs(err[1, 0] - err[1, 1]) > 20:
                    continue
                lead = err[:, 1] - err[:, 0]
                links.append(
                    dict(
                        series=series,
                        delay=sources[0, 0] - sources[1, 0],
                        before=lead[1] - lead[0],
                        after=lead[3] - lead[1],
                        first=lead[3] > 0,
                    )
                )
    df = pd.DataFrame(links)
    df["group"] = np.select([df.delay == 0, df.delay <= 8], ["tie", "1-8"], default="9-16")
    df.groupby("group").agg(
        links=("series", "size"),
        series=("series", "nunique"),
        before=("before", "mean"),
        after=("after", "mean"),
        first=("first", "sum"),
    ).to_csv(OUT / "pulsedouble.csv")


if __name__ == "__main__":
    main()

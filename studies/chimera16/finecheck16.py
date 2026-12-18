"""Test fixed-horizon displacement forecasts against independent later positions inside the history."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")[: len(d)]
    xy = x[..., :2]
    valid = (x[..., 5] > 0).all(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][: len(d), 2] > 0
    peer = np.load(OUT / "demosound-local.npz")["events"][: len(d), -2, :, 1]
    loc = x[:, -5, :, None, :3] + (x[:, -9, :, None, :3] - x[:, -5, :, None, :3]) * peer[:, None, :, 1:2] / 32
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    step = (
        (peer[:, None, :, 0] > 0) & opp & (np.linalg.norm(loc - peer[:, None, :, 3:6], axis=-1) <= peer[:, None, :, 2])
    ).any(2)
    base = xy[:, -5]
    rows = []
    for t in [1, 2, 4]:
        actual = xy[:, t - 5] - base
        slow = (base - xy[:, -9]) / 4
        fast = base - xy[:, -6]
        med = (base - xy[:, -7]) / 2
        braking = (np.linalg.norm(slow, axis=-1) > 12) & (np.linalg.norm(fast, axis=-1) < 5)
        for group, use in dict(all=valid, brake=valid & braking, step=valid & step, fire=valid & fire).items():
            for model, v in dict(still=slow * 0, half=slow, quarter=med, eighth=fast, blend=(slow + fast) / 2).items():
                e = np.linalg.norm(actual - t * v, axis=-1)
                delta = np.linalg.norm(actual - t * slow, axis=-1) - e
                series = (
                    pd.DataFrame(dict(d=delta[use], series=d.series.to_numpy()[np.where(use)[0]]))
                    .groupby("series")
                    .d.mean()
                )
                rows.append(
                    dict(
                        seconds=t / 8,
                        group=group,
                        model=model,
                        n=use.sum(),
                        mean=e[use].mean(),
                        median=np.median(e[use]),
                        p90=np.quantile(e[use], 0.9),
                        positive=(series > 0).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "finecheck.csv", index=False)


if __name__ == "__main__":
    main()

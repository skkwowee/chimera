"""Compare moving off a shot with staying exposed to the same opponent."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    n = len(load_forecasts()[0])
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n]
    fire = np.load(OUT / "fireclock-local.npz")
    age = fire["age"][:n]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    future = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    rows = []
    for bin_id in [1, 2]:
        r, i = np.where((age >= 32 * (3 - bin_id)) & (age < 32 * (4 - bin_id)) & (fine[:, -1, :, 5] > 0))
        b = 16 - age[r, i] // 8
        # Enter the comparison at the first half-second sample following discharge.
        t = bin_id - 4
        threat = view[r, t, :, i] & (np.arange(10) // 5 != i[:, None] // 5)
        keep = threat.any(1)
        r, i, b, threat = [x[keep] for x in (r, i, b, threat)]
        interval = b[:, None] + np.arange(-1, 3)
        z = fine[r[:, None], interval, i[:, None]]
        speed = 8 * np.linalg.norm(np.diff(z[..., :2], axis=1), axis=-1)
        fast = speed[:, 2] > 100
        clear = ~(view[r, t + 1, :, i] & threat).any(1)
        active = (fine[r, 4 * (bin_id + 2), :, 5] > 0) & threat
        damage = future[r, :, i]
        hit = ((damage > 0) & (damage <= 128) & threat).any(1)
        good = (z[..., 5] > 0).all(1) & (speed.max(1) < 500)
        for group, mask in dict(all=good, slow=good & (speed[:, 0] < 40), live=good & active.any(1)).items():
            for name, flag in dict(fast=fast, other=~fast).items():
                m = mask & flag
                rows.append(
                    dict(
                        bin_id=bin_id,
                        group=group,
                        action=name,
                        n=m.sum(),
                        clear=(clear & m).sum(),
                        hit=(hit & m).sum(),
                        mean_speed=speed[m, 2].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "fineexit.csv", index=False)


if __name__ == "__main__":
    main()

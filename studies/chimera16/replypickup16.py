"""Count nearby same-type gains in complete historical windows after a death."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    n = len(load_forecasts()[0])
    d, h, _, _ = development()
    h = h[:n]
    live = h[..., 5] > 0
    guns = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, :, :, 6:10] > 0
    arms = np.concatenate([guns, (np.load(OUT / "kits-local.npy")[:n] > 0)[..., None]], 3)
    r, t, v, k = np.where((live[:, :-4] & ~live[:, 1:-3])[..., None] & arms[:, :-4])
    # t is the last living snapshot. Follow for 1.5 seconds from first dead frame.
    valid = (t >= 4) & (d.seconds.to_numpy()[r] * 2 + t >= 20)
    r, t, v, k = [a[valid] for a in (r, t, v, k)]
    frame = d.iloc[r][["series", "demo", "round", "seconds"]].copy()
    frame["time"] = frame.seconds * 2 + t - 16
    frame["slot"] = v
    frame["item"] = k
    first = ~frame.duplicated(["series", "demo", "round", "time", "slot", "item"])
    r, t, v, k = [a[first] for a in (r, t, v, k)]
    pos = h[r, t, v, :3]
    current = arms[r, t, :, k]
    ally = v[:, None] // 5 == np.arange(10) // 5
    rows = []
    for family, keep in [("gun", k < 4), ("kit", k == 4)]:
        for side, team in [("ally", ally), ("opponent", ~ally)]:
            if family == "kit" and side == "opponent":
                continue
            for timing, steps in [("before", range(-3, 1)), ("after", range(1, 5))]:
                # Four transitions either side, requiring equal available history.
                mask = keep
                hit = np.zeros_like(current)
                for step in steps:
                    at = t + step
                    gained = arms[r, at, :, k] & ~arms[r, at - 1, :, k] & live[r, at] & live[r, at - 1]
                    near = np.linalg.norm(h[r, at, :, :3] - pos[:, None], axis=2) <= 250
                    hit |= gained & near & team & (v[:, None] != np.arange(10))
                rows.append(
                    dict(
                        family=family,
                        side=side,
                        timing=timing,
                        events=mask.sum(),
                        matches=hit[mask].any(1).sum(),
                        multiple=(hit[mask].sum(1) > 1).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replypickup.csv", index=False)


if __name__ == "__main__":
    main()

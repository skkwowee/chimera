"""Potential guard sight during CT approaches on development only.

Crossings are net over the previous second, with both endpoints postplant.
Nested 3-D radii measure approach, not legal defuse reach. A retained sight
means both endpoints, not necessarily continuous. Each row counts directed
live T-CT pairs. Mixed subsets compare guards to other Ts for the same CT.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(dev.win, d.win[:n])
    g = np.load(OUT / "guardray-local.npz")
    valid = g["valid"][:n].all(1)
    site = np.load(DEST / "clock_local.npy")[:n, 1:]
    dist = np.linalg.norm(h[:n, -3:, 5:, :3] - site[:, None, None], axis=-1)
    live = h[:n, -1, :, 5] > 0
    sight = g["possible"][:n, ..., 0]
    real = np.load(OUT / "pastview-local.npz")["possible"][:n, -1, :5, 5:]
    tick = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :5, 5:, 0]
    rows = []
    for radius in [150, 350, 600]:
        eligible = valid[:, None] & live[:, 5:] & (dist[:, 0] > radius) & (dist[:, -1] <= radius)
        r, j = np.where(eligible)
        live_t = live[r, :5]
        old, new = sight[r, 0], sight[r, -1]
        mixed = (new & live_t).any(1) & (~new & live_t).any(1)
        pair = real[r, :, j]
        status = np.select([old & new, old, new], ["retained", "lost", "gained"], default="neither")
        event = tick[r, :, j]
        for sec in [1, 3]:
            hit = (event > 0) & (event <= sec * 64) & live_t
            for group, mask in [
                ("all", live_t),
                ("mixed", live_t & mixed[:, None]),
                ("actual_visible", live_t & pair),
                ("actual_hidden", live_t & ~pair),
            ]:
                for label, role in [
                    ("all", live_t),
                    ("guard", new),
                    ("other", ~new),
                    *((key, status == key) for key in ["retained", "lost", "gained", "neither"]),
                ]:
                    use = mask & role
                    entrants = use.any(1)
                    if not entrants.any():
                        continue
                    rows.append(
                        dict(
                            radius=radius,
                            seconds=sec,
                            group=group,
                            role=label,
                            windows=np.unique(r[entrants]).size,
                            series=dev.series.iloc[r[entrants]].nunique(),
                            entrants=entrants.sum(),
                            pairs=use.sum(),
                            actual_visible=pair[use].sum(),
                            damaging_pairs=hit[use].sum(),
                            rate=hit[use].mean(),
                            entrants_hit=(hit & use).any(1).sum(),
                            equal_entrant_rate=((hit & use).sum(1)[entrants] / use.sum(1)[entrants]).mean(),
                        )
                    )
        assert (new <= live_t).all()
    df = pd.DataFrame(rows)
    for _, block in df.groupby(["radius", "seconds", "group"]):
        count = block.set_index("role").pairs
        assert count["all"] == count.get("guard", 0) + count.get("other", 0) == count.sum() / 3
    df.to_csv(OUT / "guardcontact.csv", index=False)
    print(
        df[(df.seconds == 3) & ((df.group == "all") | ((df.radius == 350) & df.role.isin(["guard", "other"])))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

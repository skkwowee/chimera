"""Adjacent distance bands for the same 1100-unit pickup emission."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z = pd.read_pickle(OUT / "pickcue-local.pkl")
    z = z[(z.row < n) & (z.radius == 1100) & ~z.silent & ~z.bundle & (z.lag > 32) & (z.lag < 256)]
    z = z.reset_index(drop=True)
    a, i = np.where((h[z.row, -1, :, 5] > 0) & (np.arange(10) // 5 != z.slot.to_numpy()[:, None] // 5))
    r = z.row.to_numpy()[a]
    j = z.slot.to_numpy()[a]
    lag = z.lag.to_numpy()[a]
    g = 16 - (lag - 1) // 32
    assert (g < 16).all()
    loc = z[["x", "y", "z"]].to_numpy()[a]
    frac = (lag - (16 - g) * 32) / 32
    pos = h[r, g, i, :3] * (1 - frac[:, None]) + h[r, g - 1, i, :3] * frac[:, None]
    vec = loc - pos
    dist = np.linalg.norm(vec, axis=1)
    theta = np.rad2deg(np.arctan2(vec[:, 1], vec[:, 0]))

    def err(t):
        return np.abs((theta - h[r, t, i, 3] + 180) % 360 - 180)

    view = np.load(OUT / "pastview-local.npz")["possible"]
    hidden = ~(view[r, g - 9, i, j] | view[r, g - 8, i, j])
    frame = pd.DataFrame(
        dict(
            event=a,
            series=d.series.to_numpy()[r],
            bomb=z.bomb.to_numpy()[a],
            death=z.death.to_numpy()[a],
            hidden=hidden,
            inside=dist <= 1100,
            gap=abs(dist - 1100),
            prior=err(g - 2) - err(g - 1),
            post=err(g) - err(g + 1),
        )
    )
    rows = []
    for band in [100, 250]:
        for label, sub in [("all", frame), ("hidden", frame[hidden]), ("quiet_hidden", frame[hidden & ~frame.death])]:
            near = sub[sub.gap <= band]
            for inside, p in near.groupby("inside"):
                rows.append(
                    dict(
                        band=band,
                        group=label,
                        inside=inside,
                        pairs=len(p),
                        events=p.event.nunique(),
                        series=p.series.nunique(),
                        c4=p.bomb.sum(),
                        prior=p.prior.mean(),
                        post=p.post.mean(),
                        difference=(p.post - p.prior).mean(),
                        turn_15=(p.post >= 15).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "pickrange.csv", index=False)


if __name__ == "__main__":
    main()

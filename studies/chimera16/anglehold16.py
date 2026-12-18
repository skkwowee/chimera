"""While all static rays are blocked, is aim near the last possible sighting?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from social16 import peer_index


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -9:]
    live = h[:, -1, :, 5] > 0
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    static = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, -1].any(-1)
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    r, a, b = np.where(valid & ~static & seen[:, :-1].any(1))
    t = np.where(seen[r, :-1, a, b], np.arange(8), -1).max(1)
    assert (t >= 0).all() and not seen[r, -1, a, b].any()
    x = h[r, -1, a]
    eye = x[:, :3].copy()
    eye[:, 2] += 64 - 18 * x[:, 11]
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)

    def close(y):
        delta = y[:, :3] - eye
        delta[:, 2] += 45 - 14 * y[:, 11]
        return (aim * delta).sum(1) / np.linalg.norm(delta, axis=1).clip(min=1) >= np.cos(np.deg2rad(10))

    old = close(h[r, t, b])
    current = close(h[r, -1, b])
    peer = peer_index(live)[r, b]
    fake = close(h[r, t, peer])
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    own = damage[r, a, b]
    other = damage[r, b, a]
    rows = []
    for age, flag in [("all", t >= 0), ("recent", t >= 6), ("earlier", t < 6)]:
        for name, test, sub in [
            ("last", old, flag),
            ("current", current, flag),
            ("peer", fake, flag & (peer != b)),
            ("last_off_current", old, flag & ~current),
        ]:
            for hold in [True, False]:
                m = sub & (test == hold)
                if not m.any():
                    continue
                rows.append(
                    dict(
                        age=age,
                        bearing=name,
                        aligned=hold,
                        pairs=m.sum(),
                        windows=len(np.unique(r[m])),
                        series=dev.series.iloc[r[m]].nunique(),
                        outgoing=(own[m] > 0).sum(),
                        incoming=(other[m] > 0).sum(),
                        either=((own[m] > 0) | (other[m] > 0)).sum(),
                        wins=(dev.win.to_numpy()[r[m]] == (a[m] < 5)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "anglehold.csv", index=False)


if __name__ == "__main__":
    main()

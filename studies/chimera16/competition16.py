"""One newly peripheral opponent per observer. Compare outgoing first-hit times."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import channels


def degrees(x):
    eye = x[..., :3].copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    body = x[..., :3].copy()
    body[..., 2] += 45 - 14 * x[..., 11]
    delta = body[:, None] - eye[:, :, None]
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    dot = (delta * forward[:, :, None]).sum(-1) / np.linalg.norm(delta, axis=3).clip(min=1)
    return np.rad2deg(np.arccos(dot.clip(-1, 1)))


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    theta = degrees(h[:n, -1])
    info = channels(h, True)
    with np.load(OUT / "outcomes-local.npz") as cache:
        damage = cache["damage"][:n]
    ticks = np.where(damage > 0, damage, 999)
    rows = []
    for name in ("available", "unimpaired"):
        seen = valid & info[name][:n, 1]
        new = seen & ~info[name][:n, 0]
        for threshold in (10, 15, 20):
            central = valid & (theta <= threshold)
            peripheral = new & (theta > threshold)
            r, a = np.where(peripheral.any(2))
            j = np.where(peripheral, theta, np.inf).argmin(2)[r, a]
            assert peripheral[r, a, j].all()
            hit = ticks[r, a, j]
            vis = (central & seen)[r, a]
            aligned = central[r, a]
            # Race visible central opponents if present, otherwise all aligned ones.
            for label, keep, group in (
                ("visible", vis.any(1), vis),
                ("aligned_hidden", aligned.any(1) & ~vis.any(1), aligned),
                ("none", ~aligned.any(1), aligned),
            ):
                if not keep.any():
                    continue
                u = hit[keep]
                v = np.where(group[keep], ticks[r[keep], a[keep]], 999).min(1)
                for horizon in (32, 64, 128):
                    b = np.where(u <= horizon, u, 999)
                    c = np.where(v <= horizon, v, 999)
                    outcomes = [b < c, c < b, (b == c) & (b <= horizon), (b == c) & (b == 999)]
                    assert np.all(np.sum(outcomes, axis=0) == 1)
                    rows.append(
                        dict(
                            channel=name,
                            degrees=threshold,
                            center=label,
                            seconds=horizon / 64,
                            observers=len(u),
                            windows=np.unique(r[keep]).size,
                            series=dev.series.iloc[r[keep]].nunique(),
                            median_angle=np.median(theta[r[keep], a[keep], j[keep]]),
                            peripheral_first=(b < c).sum(),
                            central_first=(c < b).sum(),
                            tied=outcomes[2].sum(),
                            neither=outcomes[3].sum(),
                            peripheral_hits=(b <= horizon).sum(),
                            peripheral_rate=(b <= horizon).mean(),
                            central_hits=(c <= horizon).sum(),
                        )
                    )
    t = pd.DataFrame(rows)
    print(t[(t.degrees == 15)].round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "competition.csv", index=False)


if __name__ == "__main__":
    main()

"""Measure view rotation toward a fixed prior opponent bearing with matched controls."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from perception16 import channels


def forward(x):
    yaw, pitch = np.deg2rad(x[..., 3:5].astype(float)).transpose(2, 0, 1)
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)


def angle(a, b):
    return np.rad2deg(np.arccos((a * b).sum(-1).clip(-1, 1)))


def main():
    _, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    info = channels(h, True)
    x = h[:n, -2]
    live = (x[..., 5] > 0) & (h[:n, -1, :, 5] > 0)
    ids = np.arange(10)
    eligible = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    prior = info["unimpaired"][:n, 0] & eligible
    spot = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -3:-1]
    onset = spot[:, 1] & ~spot[:, 0]
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -1]
    eye = x[..., :3].astype(float)
    body = eye.copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    body[..., 2] += 45 - 14 * x[..., 11]
    delta = body[:, None] - eye[:, :, None]
    bearing = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1e-8)
    old = forward(x)[:, :, None]
    now = forward(h[:n, -1])[:, :, None]
    # Reflect actual turn about the old view axis, matching initial angle and turn size.
    mirror = 2 * (now * old).sum(-1, keepdims=True) * old - now
    np.testing.assert_allclose(angle(old, now), angle(old, mirror), atol=1e-5)
    initial = angle(old, bearing)
    gain = initial - angle(now, bearing)
    placebo = initial - angle(mirror, bearing)
    records = []
    for cohort, mask in (
        ("prior_sight", prior),
        ("new_spot", prior & onset),
        ("persistent_spot", prior & spot[:, 1] & spot[:, 0]),
    ):
        for subset, keep in (("all", mask), ("no_pair_damage", mask & ~damage & ~damage.swapaxes(1, 2))):
            r, i, j = np.where(keep)
            alt = eligible[r, i] & ~prior[r, i] & ~spot[r, 1, i]
            gap = abs(initial[r, i] - initial[r, i, j, None])
            choice = np.where(alt, gap, np.inf).argmin(1)
            ok = alt[np.arange(len(r)), choice] & (gap[np.arange(len(r)), choice] <= 5)
            for control, selected, other in (
                ("mirror", np.ones(len(r), bool), placebo[r, i, j]),
                ("unseen", ok, gain[r, i, choice]),
            ):
                if not selected.any():
                    continue
                a = gain[r, i, j][selected]
                b = other[selected]
                s = dev.series.to_numpy()[r[selected]]
                series = pd.Series(a - b).groupby(s).mean()
                records.append(
                    dict(
                        cohort=cohort,
                        subset=subset,
                        control=control,
                        links=len(a),
                        windows=np.unique(r[selected]).size,
                        series=len(series),
                        positive_series=(series > 0).sum(),
                        initial_deg=initial[r, i, j][selected].mean(),
                        gain_deg=a.mean(),
                        control_deg=b.mean(),
                        difference_deg=(a - b).mean(),
                        closer=(a > 0).mean(),
                        control_closer=(b > 0).mean(),
                    )
                )
    result = pd.DataFrame(records)
    print(result.round(3).to_string(index=False))
    result.to_csv(Path(__file__).parent / "development/turnreply.csv", index=False)


if __name__ == "__main__":
    main()

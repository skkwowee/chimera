"""Check source registration and list anonymous sound opportunities for a development window."""

import argparse

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def check(dev, h, events):
    rows = []
    names = dev.series.astype(str) + "/" + dev.demo
    for k, label in enumerate(("other", "step")):
        ev = events[:, :, :, k]
        r, t, j = np.where(ev[..., 0] > 0)
        age = ev[r, t, j, 1, None] / 32
        a, b = h[r, t, j], h[r, t + 1, j]
        active = (a[:, 5] > 0) & (b[:, 5] > 0)
        pos = a[:, :3] * age + b[:, :3] * (1 - age)
        error = np.linalg.norm(ev[r, t, j, 3:] - pos, axis=1)
        at_cut = (age[:, 0] == 0) & active
        assert len(error) and np.isfinite(error).all()
        speed = 2 * np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
        rows.append(
            dict(
                kind=label,
                demos=names.iloc[r].nunique(),
                windows=np.unique(r).size,
                events=int(ev[..., 0].sum()),
                bins=len(r),
                active=active.sum(),
                median_error=np.median(error[active]),
                p95_error=np.quantile(error[active], 0.95),
                aligned=at_cut.sum(),
                median_aligned_error=np.median(error[at_cut]),
                median_speed=np.median(speed[active]),
                walking=b[active, 10].mean(),
                radius1100=(ev[r, t, j, 2] == 1100).sum(),
            )
        )
    return pd.DataFrame(rows)


def timeline(h, ev, view, shots, damage):
    rows = []
    for t in range(5, 9):
        for j in range(10):
            event = ev[t - 1, j]
            shot = int(shots[t - 5, j])
            for k, signal in enumerate(("other", "step", "gunfire")):
                count = shot if k == 2 else int(event[k, 0])
                if not count:
                    continue
                lag = 0 if k == 2 else int(event[k, 1])
                point = h[t, j, :3] if k == 2 else event[k, 3:]
                radius = None if k == 2 else float(event[k, 2])
                for i in range(10):
                    if i // 5 == j // 5 or min(h[t, i, 5], h[t - 1, i, 5]) <= 0:
                        continue
                    p = h[t, i, :3] * (1 - lag / 32) + h[t - 1, i, :3] * (lag / 32)
                    delta = point - p
                    dist = np.linalg.norm(delta)
                    unit = delta / max(1, dist)

                    def error(at, i=i, unit=unit):
                        yaw, pitch = np.deg2rad(h[at, i, 3:5])
                        look = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
                        return np.rad2deg(np.arccos(np.clip(look @ unit, -1, 1)))

                    turn = error(t) - error(t + 1) if t < 8 and h[t + 1, i, 5] > 0 else None
                    rows.append(
                        dict(
                            bin_end_s=(t - 8) / 2,
                            source=j,
                            listener=i,
                            signal=signal,
                            count=count,
                            distance=round(float(dist)),
                            radius=radius,
                            in_range=None if radius is None else bool(dist <= radius),
                            possible_sight=bool(view[t, i, j]),
                            source_hit_listener=bool(damage[t - 5, j, i]),
                            source_hit_ally=bool(damage[t - 5, j].sum() > damage[t - 5, j, i]),
                            next_turn_deg=turn,
                        )
                    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int)
    args = parser.parse_args()
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -9:]
    events = np.load(OUT / "demosound-local.npz")["events"][:n]
    if args.window is None:
        audit = check(dev, h, events)
        print(audit.to_string(index=False))
        audit.to_csv(OUT / "soundaudit.csv", index=False)
    else:
        i = args.window
        assert 0 <= i < n
        view = np.load(OUT / "pastview-local.npz")["possible"][i]
        shots = np.load(OUT / "fireclock-local.npz")["counts"][i]
        damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[i, -4:]
        out = timeline(h[i], events[i], view, shots, damage)
        print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

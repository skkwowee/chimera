"""Movement after the walk flag clears, matching on distance, speed and prior aim."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = development()[1][:n, -9:]
    v = np.load(OUT / "pastview-local.npz")["possible"][:n]
    steps = np.load(OUT / "demosound-local.npz")["events"][:n, :, :, 1, 0] > 0
    guns = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    frames = []
    for t in (5, 6, 7):
        run = (x[:, t - 1, :, 10] > 0) & (x[:, t, :, 10] == 0) & (x[:, t, :, 5] > 0)
        speed = np.linalg.norm(x[:, t, :, :2] - x[:, t - 1, :, :2], axis=2) * 2
        # Opponent J releases walk, listener I survives the response interval.
        eligible = run[:, J] & (speed[:, J] >= 70) & (x[:, t + 1, I, 5] > 0) & ~steps[:, t - 2, J]
        seen = v[:, t - 1 : t + 1].any(1)
        eligible &= ~seen[:, I, J] & ~seen[:, J, I]
        r, k = np.where(eligible)
        i, j = I[k], J[k]
        delta = x[r, t, j, :3] - x[r, t, i, :3]
        dist = np.linalg.norm(delta, axis=1)
        unit = delta / dist[:, None].clip(min=1)

        def error(f, r=r, i=i, unit=unit):
            yaw, pitch = np.deg2rad(x[r, f, i, 3:5]).T
            face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
            return np.rad2deg(np.arccos((face * unit).sum(1).clip(-1, 1)))

        prior = error(t - 2) - error(t - 1)
        post = error(t) - error(t + 1)
        frames.append(
            pd.DataFrame(
                dict(
                    window=r,
                    side=i // 5,
                    step=steps[r, t - 1, j],
                    distance=dist,
                    speed=speed[r, j],
                    aim=error(t),
                    prior=prior,
                    post=post,
                    quiet=~guns[r, t - 5 : t - 3, j].any(1),
                    visible=v[r, t + 1, i, j],
                )
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    rows = []
    for name, mask in [
        ("near", frame.distance <= 1100),
        ("far", frame.distance.between(1101, 1650)),
        ("near_quiet", (frame.distance <= 1100) & frame.quiet),
    ]:
        a = frame[mask & frame.step]
        b = frame[mask & ~frame.step]

        def inputs(z):
            return z[["side", "distance", "speed", "aim", "prior"]].to_numpy() / [0.1, 200, 30, 15, 10]

        cost, ix = cKDTree(inputs(b)).query(inputs(a), p=np.inf)
        use = cost <= 1
        left = a[use]
        right = b.iloc[ix[use]]
        rows.append(
            dict(
                group=name,
                step=len(a),
                no_step=len(b),
                matched=len(left),
                distinct_controls=right.index.nunique(),
                post=left.post.mean(),
                comparison=right.post.mean(),
                prior=left.prior.mean(),
                prior_comparison=right.prior.mean(),
                sight=left.visible.mean(),
                sight_comparison=right.visible.mean(),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "walkrelease.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

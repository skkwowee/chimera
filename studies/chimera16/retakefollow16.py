"""Development-only retake lead-lag comparisons over the final two seconds.

Leader is nearer the planted bomb at t-2 by at least 100 units. Compare
leader motion from t-2 to t-1 with trailer motion from t-1 to t, then
swap players within the same pair. Cosines attenuate short displacements
below 50 units. Shared approach paths, survival and common cues can yield
asymmetry without imitation. Sight is estimated for CTs looking at Ts.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    clock = np.load(DEST / "clock_local.npy")[:n]
    valid = (clock[:, 0] >= 2) & (h[:n, -5, 0, 13] > 0)
    live = h[:n, -1, 5:, 5] > 0
    xyz = h[:n, -5::2, 5:, :3]
    bomb = clock[:, None, None, 1:]
    dist = np.linalg.norm(xyz - bomb, axis=-1)
    gap = dist[:, 0, None, :] - dist[:, 0, :, None]
    r, a, b = np.where(valid[:, None, None] & live[:, :, None] & live[:, None, :] & (gap >= 100))
    prox = np.linalg.norm(xyz[r, 0, a] - xyz[r, 0, b], axis=1)
    sight = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:-2, 5:, :5].any((1, 3))
    kits = np.load(OUT / "kits-local.npy")[:n, -5, 5:] > 0
    counts = (h[:n, -5, :, 5] > 0).reshape(n, 2, 5).sum(2)
    vel = np.diff(xyz[..., :2], axis=1)
    speed = np.linalg.norm(vel, axis=-1)
    v = vel / speed[..., None].clip(min=50)
    # Remove the component toward the bomb at each interval start.
    direct = (bomb - xyz)[:, :2, :, :2]
    direct /= np.linalg.norm(direct, axis=-1, keepdims=True).clip(min=1)
    lateral = v - direct * (v * direct).sum(-1, keepdims=True)

    def dot(x, i, j):
        return (x[r, 0, i] * x[r, 1, j]).sum(1)

    forward = dot(v, a, b)
    reverse = dot(v, b, a)
    lat = dot(lateral, a, b) - dot(lateral, b, a)
    trailer = dist[r, 0, b] - dist[r, 1, b]
    approach = dist[r, 0, a] - dist[r, 1, a]
    active = (speed[r, :, a].min(1) >= 50) & (speed[r, :, b].min(1) >= 50)

    def both(x):
        return np.select([x[r, a] & x[r, b], x[r, a], x[r, b]], ["both", "leader", "trailer"], default="neither")

    groups = dict(
        all=np.full(len(r), "all"),
        sight=both(sight),
        kit=both(kits),
        ct=counts[r, 1],
        balance=np.sign(counts[r, 1] - counts[r, 0]),
    )
    rows = []
    for scope, mask in [
        ("all", r >= 0),
        ("near", prox <= 650),
        ("far", prox > 650),
        ("near_moving", active & (prox <= 650)),
        ("moving", active),
        ("leader_advances", approach >= 100),
        ("trailer_advances", trailer >= 100),
        ("both_advance", (trailer >= 100) & (approach >= 100)),
    ]:
        for key, values in groups.items():
            for val in np.unique(values[mask]):
                m = mask & (values == val)
                diff = forward[m] - reverse[m]
                by = pd.Series(diff).groupby(dev.series.to_numpy()[r[m]]).mean()
                rows.append(
                    dict(
                        scope=scope,
                        axis=key,
                        group=val,
                        pairs=m.sum(),
                        windows=np.unique(r[m]).size,
                        series=len(by),
                        positive_series=(by > 0).sum(),
                        forward=forward[m].mean(),
                        reverse=reverse[m].mean(),
                        gap=diff.mean(),
                        lateral_gap=lat[m].mean(),
                        window_gap=pd.Series(diff).groupby(r[m]).mean().mean(),
                        forward_aligned=(forward[m] > 0.8).sum(),
                        reverse_aligned=(reverse[m] > 0.8).sum(),
                        prior_alignment=(v[r[m], 0, a[m]] * v[r[m], 0, b[m]]).sum(1).mean(),
                    )
                )
    out = pd.DataFrame(rows)
    assert out.iloc[0].pairs == len(r)
    out.to_csv(OUT / "retakefollow.csv", index=False)
    print(
        out[
            (out.axis == "all")
            | ((out.scope == "near") & (out.axis != "balance"))
            | ((out.scope == "all") & (out.axis == "sight"))
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

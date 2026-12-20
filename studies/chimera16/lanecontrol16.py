"""Compare smoke crossings with yaw controls of equal unobstructed length.

Use the 251 early CT windows selected in formshot16. Compare the actual
fire_bullets direction with equal-weight left and right rotations. Common
uses the shortest static ray of the three, paired uses the shorter ray
in each actual/control pair. Native lengths reproduce the earlier control.
Cap all distances at 2000. Report equivalent window counts, bootstrap
whole series and retain windows with no smoke or little open space.
These replay estimates are conditional on selected firing and visibility
contexts. Alignment does not establish intent, bullet impacts or benefit.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from formcontext16 import contexts
from formfire16 import groups
from formshot16 import intersects
from history16 import OUT, development, load_forecasts
from risknav16 import centers


def main():
    d = load_forecasts()[0]
    h = development()[1]
    active, axes = contexts(d, h)
    r = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    r = r[groups(h, r, axes)["early_no_loss_no_sight"]]
    age = np.load(OUT / "fireclock-local.npz")["age"][r]
    j = np.where((age >= 0) & (h[r, -1, :, 5] > 0), age, 999).argmin(1)
    lag = age[np.arange(len(r)), j]
    raw = np.load(OUT / "bulletpose-local.npy", mmap_mode="r")[r, j]
    assert len(r) == 251 and (j >= 5).all() and (lag < 32).all()
    np.testing.assert_array_equal(raw[:, 0], lag + 1)
    shot = d.iloc[r].reset_index(drop=True)
    shot["seconds"] = shot.seconds - lag / 64
    clouds = centers(shot, None)
    start = raw[:, 1:4].copy()
    rotations = (10, 15, 30, 45)
    offsets = [0] + [v for k in rotations for v in (-k, k)]
    pitch = np.deg2rad(raw[:, 4, None])
    yaw = np.deg2rad(raw[:, 5, None] + offsets)
    aim = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch) * np.ones_like(yaw)], -1)
    length = np.zeros_like(yaw)
    for name, ix in shot.groupby("map").indices.items():
        mesh = Angles(name, None)
        xyz = np.repeat(start[ix], len(offsets), axis=0)
        dist = mesh.scene.run(xyz, aim[ix].reshape(-1, 3).astype("f"), query="DISTANCE")
        length[ix] = dist.reshape(-1, len(offsets)).clip(0, 2000)
        del mesh
    assert np.isfinite(length).all()
    inside = intersects(start, aim[:, :1] * 0, clouds)[:, 0]
    assert inside.sum() == 19
    ref = pd.read_csv(OUT / "formshot.csv").set_index("group")
    rd = shot.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for k in rotations:
        ix = [0, offsets.index(-k), offsets.index(k)]
        v = aim[:, ix]
        bounds = length[:, ix]
        common = bounds.min(1, keepdims=True)
        pair = np.minimum(bounds[:, :1], bounds[:, 1:])
        for method in ("native", "common", "paired"):
            actual = bounds[:, :1] if method == "native" else common if method == "common" else pair
            control = bounds[:, 1:] if method == "native" else actual
            hit = intersects(start, v[:, :1] * actual[..., None], clouds)
            rot = intersects(start, v[:, 1:] * control[..., None], clouds)
            assert hit[inside].all() and rot[inside].all()
            for scope, m in dict(all=inside | ~inside, outside=~inside).items():
                a, b = hit[m], rot[m]
                if method == "native" and k == 30:
                    assert a.sum() == ref.loc[scope, "smoke"]
                    assert b.sum() / 2 == ref.loc[scope, "rotated_mean"]
                gain = a.mean(1) - b.mean(1)
                by = pd.Series(gain).groupby(shot.series.to_numpy()[m]).agg(["sum", "size"]).to_numpy()
                draw = np.random.default_rng(16).integers(0, len(by), size=(4000, len(by)))
                num, den = by[draw].sum(1).T
                lo, hi = np.quantile(num / den, [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        yaw=k,
                        method=method,
                        windows=m.sum(),
                        rounds=np.unique(rd[m]).size,
                        series=len(by),
                        positive_series=(by[:, 0] > 0).sum(),
                        mean_actual_length=actual[m].mean(),
                        mean_control_length=control[m].mean(),
                        actual=a.mean(1).sum(),
                        left=b[:, 0].sum(),
                        right=b[:, 1].sum(),
                        rotated=b.sum() / 2,
                        actual_only=(a & ~b).sum() / 2,
                        control_only=(~a & b).sum() / 2,
                        rate_difference=gain.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lanecontrol.csv", index=False)
    print(out.query("scope=='outside'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

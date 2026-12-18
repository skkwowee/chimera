"""Vertical separation and static obstructions for stepresponse16 comparisons.

Rays use the nearest following frame, not the exact event location. The
static model estimates potential sight obstructions only. No acoustic
attenuation or listener reception is available.
"""

import numpy as np
import pandas as pd
from stepresponse16 import OUT, development, load_forecasts, observations


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(d.win[:n], dev.win)
    x = h[:n, -9:]
    events = np.load(OUT / "demosound-local.npz")["events"][:n]
    data = observations(dev, h[:n], events)
    r, i, j = data[["window", "slot", "source"]].to_numpy().T
    step = events[:, :, :, 1]
    present = step[r, :, j, 0] > 0
    starts = present[:, 4:7] & ~present[:, 3:6] & ~present[:, 2:5]
    # Onsets are at least three bins apart, so the source determines t.
    assert (starts.sum(1) == 1).all()
    t = 5 + starts.argmax(1)
    ev = step[r, t - 1, j]
    f = ev[:, 1, None] / 32
    delta = ev[:, 3:] - ((1 - f) * x[r, t, i, :3] + f * x[r, t - 1, i, :3])
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), data.distance)
    z = delta[:, 2]
    data["abs_z"] = abs(z)
    clear = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, t, i, j].any(1)
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    pitch = -np.rad2deg(np.arctan2(z, np.linalg.norm(delta[:, :2], axis=1)))
    for name, axis, target in [("yaw", 3, bearing), ("pitch", 4, pitch)]:
        error = np.abs((x[r, :, i, axis] - target[:, None] + 180) % 360 - 180)
        q = np.arange(len(r))
        data[name] = error[q, t] - error[q, t + 1] - error[q, t - 2] + error[q, t - 1]
    data["change"] = data.post - data.prior
    rows = []
    for name, sub in [
        ("quiet", data.quiet),
        ("quiet_hidden", data.quiet & data.hidden),
        ("off_axis", data.quiet & data.hidden & data.start.between(20, 120)),
    ]:
        for group, vert in [
            ("all", np.isfinite(z)),
            ("same", abs(z) < 64),
            ("different", abs(z) >= 64),
            ("above", z >= 64),
            ("below", z <= -64),
        ]:
            for ray, flag in [("all", np.isfinite(z)), ("clear", clear), ("blocked", ~clear)]:
                for lo, hi in [(0, 800), (800, 1100), (1100, 1400), (1400, 1700)]:
                    use = sub & vert & flag & (data.radius == 1100) & (data.distance > lo) & (data.distance <= hi)
                    b = data[use & data.survive]
                    if not len(b):
                        continue
                    by = b.groupby("series").change.mean()
                    rows.append(
                        dict(
                            sample=name,
                            height=group,
                            ray=ray,
                            upper=hi,
                            pairs=len(b),
                            lost=use.sum() - len(b),
                            windows=b.window.nunique(),
                            series=len(by),
                            positive=(by > 0).sum(),
                            distance=b.distance.mean(),
                            abs_z=b.abs_z.mean(),
                            start=b.start.mean(),
                            prior=b.prior.mean(),
                            post=b.post.mean(),
                            change=b.change.mean(),
                            yaw_change=b.yaw.mean(),
                            pitch_change=b.pitch.mean(),
                            window_change=b.groupby("window").change.mean().mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepheight.csv", index=False)
    print(
        out[(out["sample"] == "quiet_hidden") & (out["height"].isin(["same", "different"])) & (out.ray != "all")]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Development-only listener motion around blocked steps in demo radius.

Choose nearest live ally within 800 at step onset without inspecting shots.
Compare that ally firing within +/-8 ticks vs no nearby ally firing then.
Use fixed horizontal unit vectors at onset and average velocity over each
half second. Braking proxy is losing >=50 units/s of net displacement speed.
Both step source and listener survive to cutoff. Quiet sensitivity excludes
shots by that pair within +/-32 ticks, including after onset. No inference
of hearing, intent or causal effects. Repeated pairs can share a round.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development


def main():
    d = development()[0]
    x = np.load(OUT / "pulsefeatures-local.npz")["core"]
    r, e = np.where(x[..., 2] > 0)
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    a = np.arange(len(r))
    pose = np.empty((len(r), 4, 10, 4), np.float32)
    step = np.empty((len(r), 2), np.float32)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        z = np.flatnonzero(np.isin(r, ix))
        b = np.searchsorted(ix, r[z])
        assert np.array_equal(ix[b], r[z])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as f:
            pose[z] = f["pose"][b, j[z], :, :, :4]
            onset = f["onset"][b, j[z]]
            np.testing.assert_array_equal(onset[:, 0], x[r[z], e[z], 4] * 128)
            step[z] = onset[:, 2:4]
    pos = pose[a, :, i, 1:3]
    delta = pose[:, 1, :, 1:4] - pose[a, 1, i, None, 1:4]
    dist = np.linalg.norm(delta, axis=2)
    slots = np.arange(10)
    near = (slots // 5 == i[:, None] // 5) & (slots != i[:, None]) & (pose[:, 1, :, 0] > 0) & (dist <= 800)
    ally = np.where(near, dist, np.inf).argmin(1)
    c = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    fire = c[:, :, 2:7].sum(2) > 0
    exposed = near.any(1) & fire[a, ally]
    control = near.any(1) & ~(near & fire).any(1)
    quiet = ~c[a, i].any(1) & ~c[a, j].any(1)
    pre = 2 * (pos[:, 1] - pos[:, 0])
    post = 2 * (pos[:, 3] - pos[:, 1])
    speed = np.linalg.norm(pre, axis=1)
    end = np.linalg.norm(post, axis=1)

    def axis(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1)

    u = axis(delta[a, ally, :2])
    v = axis(step - pos[:, 1])

    def dot(a, b):
        return (a * b).sum(1)

    angle = np.degrees(np.arccos(dot(u, v).clip(-1, 1)))
    z = pd.DataFrame(
        dict(
            speed=speed,
            end=end,
            change=end - speed,
            brake=speed - end >= 50,
            ally_pre=dot(pre, u),
            ally_post=dot(post, u),
            step_pre=dot(pre, v),
            step_post=dot(post, v),
            relative_change=dot(post - pre, u - v),
        )
    )
    strata = pd.factorize(
        pd.MultiIndex.from_arrays(
            [speed // 50, dot(pre, u) // 75, dot(pre, v) // 75, angle // 60, dist[a, ally] // 400]
        )
    )[0]
    rows = []
    series = pd.factorize(d.series.to_numpy()[r])[0]
    size = series.max() + 1
    draws = np.random.default_rng(16).multinomial(size, np.ones(size) / size, size=2000)
    for name, mask in [
        ("all", angle >= 0),
        ("quiet", quiet),
        ("separated", quiet & (angle >= 90)),
        ("moving", quiet & (speed >= 100)),
    ]:
        l = mask & exposed
        b = mask & control
        left = np.bincount(strata, weights=l)[strata]
        right = np.bincount(strata, weights=b)[strata]

        # Resample series with the original common-support weights held fixed.
        def means(w, series=series, z=z, draws=draws):
            return draws @ np.bincount(series, weights=w * z.relative_change) / (draws @ np.bincount(series, weights=w))

        diff = means(l & (right > 0)) - means(b * left / right.clip(min=1))
        lo, hi = np.quantile(diff, [0.025, 0.975])
        for arm, w in [
            ("fire", l),
            ("control", b),
            ("matched_fire", l & (right > 0)),
            ("matched_control", b * left / right.clip(min=1)),
        ]:
            if not w.sum():
                continue
            rows.append(
                dict(
                    group=name,
                    arm=arm,
                    matched_relative_low=lo if arm == "matched_fire" else np.nan,
                    matched_relative_high=hi if arm == "matched_fire" else np.nan,
                    pairs=(w > 0).sum(),
                    windows=len(np.unique(r[w > 0])),
                    **dict(zip(z.columns, np.average(z, axis=0, weights=w), strict=True)),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cuemotion.csv", index=False, float_format="%.6f")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

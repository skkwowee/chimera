"""Development survivor pairs, map-blocked step within recorded radius.

Nearest ally alive within 800 chosen at onset. Compare firing in +/-8 ticks
to no nearby ally firing then. Quiet excludes listener and source shots
within +/-32 ticks. Measure absolute yaw-error reductions to fixed ally
heading, projected point or step bearing over each half-second. Projected
point is 800 horizontal units ahead of ally, not an observed target.
Matching holds initial errors, distances and prior gain in coarse strata.
Series bootstrap and dropping two largest positive contributions use fixed
weights. Aim coincidence cannot establish hearing or a shared objective.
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
    pose = np.empty((len(r), 4, 10, 5), np.float32)
    step = np.empty((len(r), 2), np.float32)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        z = np.flatnonzero(np.isin(r, ix))
        b = np.searchsorted(ix, r[z])
        assert np.array_equal(ix[b], r[z])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as f:
            pose[z] = f["pose"][b, j[z], :, :, :5]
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
    yaw = pose[a, :, i, 4]
    heading = pose[a, 1, ally, 4]
    rad = np.radians(heading)

    def angle(v):
        return np.degrees(np.arctan2(v[:, 1], v[:, 0]))

    projected = angle(delta[a, ally, :2] + 800 * np.column_stack([np.cos(rad), np.sin(rad)]))
    source = angle(step - pos[:, 1])

    def gap(x, y):
        return abs((x - y + 180) % 360 - 180)

    step_error = gap(source, yaw[:, 1])
    distance = -700 * np.log(x[r, e, 3])
    series = pd.factorize(d.series.to_numpy()[r])[0]
    size = series.max() + 1
    draws = np.random.default_rng(16).multinomial(size, np.ones(size) / size, size=2000)
    rows = []

    def summarize(name, scope, z, weights):
        def parts(w):
            return np.bincount(series, weights=w * z.net), np.bincount(series, weights=w)

        (f, n), (b, m) = map(parts, weights)
        assert n.sum() and m.sum()
        delta = f.sum() / n.sum() - b.sum() / m.sum()
        ci = np.quantile((draws @ f) / (draws @ n) - (draws @ b) / (draws @ m), [0.025, 0.975])
        keep = np.argsort(f / n.sum() - b / m.sum())[:-2]
        robust = f[keep].sum() / n[keep].sum() - b[keep].sum() / m[keep].sum()
        for role, w in zip(["fire", "control"], weights, strict=True):
            rows.append(
                dict(
                    direction=name,
                    scope=scope,
                    arm=role,
                    pairs=(w > 0).sum(),
                    **dict(zip(z.columns, np.average(z, weights=w, axis=0), strict=True)),
                    net_diff=delta,
                    low=ci[0],
                    high=ci[1],
                    drop2=robust,
                )
            )

    for name, target in [("parallel", heading), ("projected", projected), ("step", source)]:
        err = gap(yaw, target[:, None])
        pre = err[:, 0] - err[:, 1]
        post = err[:, 1] - err[:, 3]
        z = pd.DataFrame(dict(initial=err[:, 1], pre=pre, post=post, net=post - pre, turn=post >= 15))
        strata = pd.factorize(
            pd.MultiIndex.from_arrays(
                [err[:, 1] // 20, step_error // 45, dist[a, ally] // 400, distance // 400, np.floor((pre + 5) / 10)]
            )
        )[0]
        for scope, mask in [("all", near.any(1)), ("quiet", quiet), ("distinct", quiet & (gap(source, heading) >= 60))]:
            l = mask & exposed
            b = mask & control
            left = np.bincount(strata, weights=l)[strata]
            right = np.bincount(strata, weights=b)[strata]
            summarize(name, scope, z, [l & (right > 0), b * left / right.clip(min=1)])
    # Same observations and weights for projected minus step gain.
    diff = gap(yaw, projected[:, None]) - gap(yaw, source[:, None])
    prior = diff[:, 0] - diff[:, 1]
    after = diff[:, 1] - diff[:, 3]
    z = pd.DataFrame(dict(initial=diff[:, 1], pre=prior, post=after, net=after - prior, turn=after >= 15))
    strata = pd.factorize(
        pd.MultiIndex.from_arrays(
            [
                gap(yaw[:, 1], projected) // 30,
                step_error // 30,
                dist[a, ally] // 400,
                distance // 400,
                np.round(prior / 10),
            ]
        )
    )[0]
    for scope, mask in [("quiet", quiet), ("split", quiet & (gap(projected, source) >= 60))]:
        l = mask & exposed
        b = mask & control
        left = np.bincount(strata, weights=l)[strata]
        right = np.bincount(strata, weights=b)[strata]
        summarize("projected_minus_step", scope, z, [l & (right > 0), b * left / right.clip(min=1)])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lanequiet.csv", index=False, float_format="%.6f")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

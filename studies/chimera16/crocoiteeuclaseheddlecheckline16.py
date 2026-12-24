"""Audit the side of each sightline and measure continuous gaze on the frozen tap bearing."""

import numpy as np
import pandas as pd
from crocoiteeuclaseheddlefield16 import axis, project, unit, weft
from crocoiteeuclaseheddlesignal16 import design, histories, warp
from crocoiteeuclasevanesector16 import OUT, data, read, relay


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    g = read("grid", store)
    x = np.empty((len(g["r"]), 0))
    pressure = dict(design(g, x))["pressure"]
    now = next(histories(n, g))[1]
    np.testing.assert_allclose(pressure, now, atol=1e-6)
    ray = read("ray", relay)
    extra = read("ray", warp)

    def cat(k):
        return np.concatenate([ray[k], extra[k]])

    clear = cat("wall0") & ~cat("smoke0")
    j = g["j"]
    i = np.arange(len(j))
    gap = (clear[i, :, j][:, :5] != clear[i, j, :5]) & g["live"][:, :5]
    print("asymmetric", gap.any(1).sum(), gap[: len(src)].any(1).sum(), flush=True)
    o = read("tap", weft)
    p = read("probe", weft)
    field = read("field", store)
    z = o["x"][field["ix"], :33].astype(float)
    pos = z[:, -1, :5, 2:5].copy()
    pos[:, :, 2] += 45 - 14 * z[:, -1, :5, 7]
    direction = unit(pos[:, None] - field["eye"][:, :, None])
    error = np.stack([project(axis(v[:, 5:])[:, :, None], direction) for v in z.transpose(1, 0, 2, 3)], 1)
    np.testing.assert_allclose(error[:, -1], field["err"], atol=0.001)
    multi = field["off"].any(1)
    for cut in [10, 15, 20]:
        aligned = (error <= cut) & field["legal"][:, None]
        always = aligned.all(1).any((1, 2))
        last = aligned[:, -1].any((1, 2))
        for scope, mask in dict(continuous=always, intermittent=last & ~always, off=multi & ~last).items():
            rows.append(
                dict(cut=cut, scope=scope, n=mask.sum(), wins=p["win"][mask].sum(), holds=p["hold"][mask].sum())
            )
    print(rows)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddlecheckline.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

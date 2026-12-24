"""Separate opponent view rotation from bearing changes after a wound."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixfreeze16 import experiment
from crocoiteeuclaseaixwarning16 import OUT, audit, detail, main


def features(poses, lag):
    start = poses[:, 2]
    now = poses[:, -1]
    angle = start[:, 0, 3:5]

    def align(body, view):
        p = body.copy()
        p[:, 0, 3:5] = view
        return np.exp(-degrees(p)[:, 0, 1] / 12)

    def project(end, prior, steps):
        a = poses[:, end, 0, 3:5]
        delta = (a - poses[:, prior, 0, 3:5] + 180) % 360 - 180
        guess = a + steps * delta
        guess[:, 1] = guess[:, 1].clip(-89, 89)
        return align(now, guess)

    return dict(
        start=align(start, angle),
        observed=align(now, now[:, 0, 3:5]),
        rotation=align(start, now[:, 0, 3:5]),
        bearing=align(now, angle),
        prior=project(1, 0, 1 + lag / 8),
        inertia=project(2, 1, lag / 8),
        last=align(now, poses[:, -2, 0, 3:5]),
        projected=project(-2, -3, 1),
    )


def variants(initial, now, raw, order):
    f = {k: v[order] for k, v in raw.items()}
    np.testing.assert_allclose(initial[:, 7], f.pop("start"))
    np.testing.assert_allclose(now[:, 7], f["observed"])
    designs = dict(frozen=initial, current=now)
    for name, focus in f.items():
        designs[name] = np.c_[initial[:, :7], focus]
    designs["history"] = np.c_[now, initial[:, 7], f["last"], f["projected"]]
    pairs = (
        [(tag, "frozen") for tag in f]
        + [("observed", tag) for tag in f if tag != "observed"]
        + [("history", "current"), ("rotation", "bearing")]
    )
    return designs, pairs


if __name__ == "__main__":
    rows, rates = [], []
    callback = partial(experiment, {}, rows, rates, variants=variants)
    main(partial(audit, detail=partial(detail, competition=callback, pose_features=features)))
    for name, data in [("rotate", rows), ("rotaterates", rates)]:
        pd.DataFrame(data).rename(columns={"vs_aim": "vs_frozen"}).to_csv(
            OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f"
        )

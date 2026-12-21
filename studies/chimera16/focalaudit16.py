"""Sensitivity of the preplant sightline rule on frozen development odds.

When at least one static opposing line exists use the complete tactical
correction. Otherwise test only the opening-direction change at fixed
fight rate, pair mass and continuation. No adjustments once planted.
Score every pause. Report calibration, map effects and sensitivity to
the most influential rounds. Deletions are retrospective diagnostics.
"""

import numpy as np
import pandas as pd
from braidblend16 import path
from finalaudit16 import losses, metrics
from focalangle16 import predictions
from focalprice16 import SPLITS
from focaltransfer16 import contributions, layout
from gaplift16 import references
from history16 import OUT, development
from order16 import weights
from pressmatch16 import compare
from scipy.special import expit, logit
from strandgrid16 import grid


def evaluate(split, d, g):
    z, models = predictions(split)
    r = z["r"]
    with np.load(path(split)) as f:
        use = f["use"]
        wide = f["wide"][use]
    frame = d.iloc[use]
    ix = np.searchsorted(np.flatnonzero(use), r)
    y = frame.win.to_numpy()
    w = weights(frame)
    p = wide
    if split in ["maps", "teams"]:
        p = references(split, y, w)["candidate"]
    valid = (p[ix] > 0) & (p[ix] < 1)
    ray = layout(g, r)["ray"].any(1)
    first, price, full, changes = contributions(z, models)
    move = full - changes["support"].sum(1)
    total = logit(full) - logit(z["wide"])
    direction = logit(full) - logit(move)
    hybrid = np.where(ray, total, direction)

    def shift(v):
        q = p.copy()
        good = valid & (v != 0)
        q[ix[good]] = expit(logit(p[ix[good]]) + v[good])
        return q

    bank = dict(
        base=p,
        ray=shift(0.5 * total * ray),
        all=shift(0.5 * total),
        direction=shift(0.5 * direction),
        hybrid=shift(0.5 * hybrid),
        small=shift(0.25 * hybrid),
        large=shift(hybrid),
        ray_large=shift(ray * total),
    )
    rows = []
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    maps = pd.factorize(frame["map"])[0]
    for name, ref in (
        [(k, "base") for k in bank if k != "base"]
        + [("hybrid", k) for k in ("ray", "all", "direction")]
        + [("ray_large", "ray"), ("large", "hybrid")]
    ):
        a, b = bank[ref], bank[name]
        value = (y - a) ** 2 - (y - b) ** 2
        per = np.bincount(rd, w * value)
        mass = np.bincount(rd, w)
        keep = np.argsort(-per)[5:]

        def calibration(q):
            return metrics((losses(q, y) * w[:, None]).sum(0))

        ca, cb = calibration(a), calibration(b)
        paired = compare(frame, y, a, b, w)
        np.testing.assert_allclose([ca[0], cb[0]], [paired["base"], paired["brier"]])
        rows.append(
            dict(
                split=split,
                ref=ref,
                model=name,
                **paired,
                log_gain=ca[1] - cb[1],
                old_ece=ca[2],
                ece=cb[2],
                drop_best5=per[keep].sum() / mass[keep].sum(),
                changed=(abs(b - a) > 1e-12).sum(),
                mean_delta=w @ abs(a - b),
                rounds_up=(per > 1e-12).sum(),
                rounds_down=(per < -1e-12).sum(),
                worst_map=(np.bincount(maps, w * value) / np.bincount(maps, w)).min(),
            )
        )
    return rows


def main():
    d = development()[0]
    g = grid()
    df = pd.DataFrame([row for split in SPLITS for row in evaluate(split, d, g)])
    df.to_csv(OUT / "focalaudit.csv", index=False)
    print(
        df.query("split in ['teams','maps'] and (ref=='base' or ref=='ray')")[
            ["split", "ref", "model", "brier", "gain", "series_low", "series_high", "ece", "drop_best5", "map_up"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Frozen development ensemble. Test preplant changes without fitting on errors.

Use half the difference in held log odds to update each reference.
Preserve endpoints, all postplant predictions and full replay weights.
Single-snapshot fits ignore previous samples. Sensitivity to position,
movement and victim assignment is exploratory after repeated screens.
"""

import numpy as np
import pandas as pd
from finalaudit16 import losses, metrics
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    series = pd.factorize(d.series)[0]
    rows = []
    for split in ("maps", "teams"):
        with np.load(OUT / f"radarwin-{split}-local.npz") as z:
            r = z["r"]
            p = {k: logit(z[k].clip(1e-6, 1 - 1e-6)) for k in z.files if k != "r"}
        for ref, base in references(split, y, w).items():
            b = metrics(w @ losses(base, y))
            variants = dict(
                space=("win_route", "win_roster"),
                motion=("win_move", "win_route"),
                next=("win_move_next", "win_move"),
                joint=("joint_move_next", "win_move"),
                team=("win_same_side", "win_move"),
                who=("win_move_next", "win_same_side"),
                plant=("joint_move_next", "win_move_next"),
                all=("joint_move_next", "win_roster"),
                side=("win_same_side", "win_neutral"),
                fixed=("win_route_next", "win_route"),
            )
            for key, (k, k0) in variants.items():
                for scale in (0.5, 1.0):
                    pred = base.copy()
                    pred[r] = expit(logit(base[r]) + scale * (p[k] - p[k0]))
                    assert np.isfinite(pred).all()
                    loss = losses(pred, y)
                    m = metrics(w @ loss)
                    delta = (base - y) ** 2 - loss[:, 0]
                    values = np.bincount(series, w * delta)
                    keep = ~np.isin(series, values.argsort()[-2:])
                    nonuke = d["map"].ne("nuke").to_numpy()
                    rows.append(
                        dict(
                            split=split,
                            baseline=ref,
                            feature=key,
                            scale=scale,
                            updated=len(r),
                            ref_brier=b[0],
                            brier=m[0],
                            **interval(d, w, delta),
                            logloss=m[1],
                            log_gain=b[1] - m[1],
                            ece=m[2],
                            ece_gain=b[2] - m[2],
                            omit_two=np.average(delta[keep], weights=w[keep]),
                            without_nuke=np.average(delta[nonuke], weights=w[nonuke]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "radarlift.csv", index=False)
    print(out.query("baseline=='candidate' and scale==.5 and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

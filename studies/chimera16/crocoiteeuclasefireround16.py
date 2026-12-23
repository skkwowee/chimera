"""Separate prospective shifts from updates after observing one second.
The later panel requires realized health and is unavailable at the alert."""

import numpy as np
import pandas as pd
from crocoitecostnet16 import rotate
from crocoiteeuclasebalancedata16 import SIDE
from crocoiteeuclasefiregate16 import FILE, GRID, HISTORY, NET, OUT, development, forecasts, sample, score, units
from scipy.special import expit


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(HISTORY) as h:
        q = a["q"]
        t, u = a["t"], a["u"]
        meta = dict(r=z["r"][a["s"]])
        live = a["live"]
        actual = a["actual"]
        win = a["win"]
        perm = rotate(live)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp, shot = forecasts(a, b, f, h, key)
            prior = a[key + "combat"]
            shooter = np.zeros_like(live)
            shooter[t, u] = shot
            wrong = np.take_along_axis(shooter, perm, axis=1)
            groups = units(
                meta, q, dict(all=q >= 0, firing=shooter.any(1), both=shooter[:, :5].any(1) & shooter[:, 5:].any(1))
            )
            before = dict(zero=prior, **{k: prior - v @ SIDE for k, v in pp.items()})
            base = before["hybrid"]
            innovation = pp["hybrid"] - actual
            known = prior - actual @ SIDE
            np.testing.assert_allclose(base + innovation @ SIDE, known)
            after = dict(
                known=known,
                old=prior,
                pred=base,
                shooters=base + (innovation * shooter) @ SIDE,
                others=base + (innovation * ~shooter) @ SIDE,
                wrong=base + (innovation * wrong) @ SIDE,
                extra=known + 0.5 * (innovation * shooter) @ SIDE,
                less=known - 0.5 * (innovation * shooter) @ SIDE,
                half=base + 0.5 * innovation @ SIDE,
            )
            for panel, models, ref in (("forecast", before, "zero"), ("update", after, "known")):
                cost = {k: np.c_[(expit(v) - win) ** 2, np.logaddexp(0, v) - win * v] for k, v in models.items()}
                score(rows, d, groups, split, panel, cost, ["win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefireround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

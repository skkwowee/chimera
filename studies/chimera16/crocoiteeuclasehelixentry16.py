"""At the first kill with a screened candidate per round, look for
a responder already moving into a shot. Later samples are labels only."""

import numpy as np
import pandas as pd
from crocoiteeuclasehelixray16 import FILE as RAY
from crocoiteeuclasehelixray16 import degrees
from crocoiteeuclasehelixscore16 import OUT, load
from crocoiteeuclasepeelcontrast16 import contrasts
from crocoitefeedscore16 import first


def main():
    rows = []
    b, z, d, _ = load()
    with np.load(RAY) as r:
        proj = r["projection"]
    s = b["s"]
    a = b["killer"]
    idx = np.arange(len(s))
    x = b["x"][idx, a]
    v = 5 * (1 - a[:, None] // 5) + np.arange(5)
    ok = b["mask"][idx, a] & ~(x[:, :, 10] > 0) & (x[:, :, 20] == 0)
    # Select by current distance and aim alone, before looking at projection.
    rank = np.where(ok, x[:, :, 2] + x[:, :, 3], np.inf)
    slot = rank.argmin(1)
    u = v[idx, slot]
    rr = z["r"][s]
    chosen = first(rr, z["t"][s], ok.any(1), -rank.min(1))
    mask = np.zeros(len(s), bool)
    mask[chosen] = True
    current = x[idx, slot]
    near = current[:, 11] > np.exp(-600 / 500)
    aligned = current[:, 12] > np.exp(-15 / 10)
    gun = (current[:, 18] > 0) & (current[:, 19] == 0)
    strata = near.astype(int) + 2 * aligned + 4 * gun + 8 * (current[:, 21] > 0) + 16 * (current[:, 14] <= 0.5)
    proj = proj[idx, a, slot]
    future = []
    for offset in (8, 16, 32):
        h = np.searchsorted(z["off"], offset)
        pose = z["x"][s, h]
        line = z["view"][s, h - 1, u, a]
        future.append(line & (pose[idx, u, 14] <= 0) & (degrees(pose)[idx, u, a] <= 45))
    later = np.stack(future, 1).any(1)
    hit = b["give"][idx, a, slot] <= 64
    reply = b["y"][idx, a, slot]
    loss = b["y"][idx, u].any(1)
    win = (b["win"] > 0) == (u < 5)
    outcomes = np.c_[later, hit, reply, loss, win]
    for sign, name in enumerate(("forward", "back")):
        # Positive line and frozen aim within 45 degrees.
        entry = (proj[:, sign, :, 1] >= np.exp(-45 / 15)).any(1)
        for tag, codes in (("raw", rr * 0), ("matched", strata)):
            contrasts(
                rows,
                d.series.to_numpy()[rr],
                name + "_" + tag,
                mask,
                entry,
                codes,
                outcomes,
                ["view", "hit", "reply", "dead", "win"],
            )
    pd.DataFrame(rows).rename(columns={"covered": "entry", "control": "other"}).to_csv(
        OUT / "crocoiteeuclasehelixentry.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()

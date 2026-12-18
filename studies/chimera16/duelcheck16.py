"""Out-of-fold health assignment checks and single-player model sensitivity."""

import numpy as np
import pandas as pd
from duelscore16 import evaluate
from hazard16 import GROUP
from history16 import OUT, development, load_forecasts
from order16 import sequence
from scipy.special import expit, logit


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    hp = development()[1][:n, -1, :, 5]
    live = hp > 0
    side = np.arange(10) // 5
    team = hp.reshape(-1, 2, 5).sum(2) / live.reshape(-1, 2, 5).sum(2).clip(min=1)
    gap = hp - team[:, side]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    mutual = (view & view.swapaxes(1, 2) & live[:, None, :] & (side[:, None] != side)).any(2)
    rows = []
    players = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        share = ref[:, GROUP[1]].sum(1) / ref[:, GROUP].sum((1, 2))
        z = np.load(OUT / f"duelaudit-{split}-local.npz")
        masked = z["masked"]
        q = {k: z[k][:, 0].sum(1) / z[k].sum((1, 2)) for k in ("own", "mean")}
        q.update(fixed=masked[:, 10], forward=masked[:, 11], reverse=masked[:, 12], both=masked[:, 11:].mean(1))
        delta = (q["own"][:, None] - masked[:, :10]) * (1 - 2 * side) * 100
        assert np.max(abs(delta[~live | (gap == 0)])) < 0.0002
        uniform = ((gap == 0) | ~live).all(1)
        np.testing.assert_allclose(q["own"][uniform, None] + np.zeros(3), masked[uniform, 10:], atol=2e-6)
        for seen in (False, True):
            for name, flag in [("low", gap <= -20), ("high", gap >= 20)]:
                sel = live & flag & (mutual == seen)
                players.append(
                    dict(
                        split=split,
                        mutual=seen,
                        hp=name,
                        slots=sel.sum(),
                        mean_pp=delta[sel].mean(),
                        median_pp=np.median(delta[sel]),
                    )
                )
        pairs = []
        for k in ("mean", "fixed", "forward", "reverse", "both"):
            q["delta_" + k] = expit(logit(share) + logit(q["own"]) - logit(q[k]))
            pairs.extend([(k, "own"), ("counts", "delta_" + k)])
        rows.extend(evaluate(split, dev, q, sequence(), pairs))
    pd.DataFrame(rows).to_csv(OUT / "duelcheck.csv", index=False)
    pd.DataFrame(players).to_csv(OUT / "duelplayers.csv", index=False)


if __name__ == "__main__":
    main()

"""Timing diagnostics for the post-hoc opening gear gate, development only.

All summaries retain original scoring weights. Gain is conditional, contribution
is on the full forecast scale. The earliest snapshot is not reweighted by round.
Bands are half-open. Late means at least 60 seconds and still preplant.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit
from weightbuy16 import gear


def main():
    d = load_forecasts()[0]
    n = len(d)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    gate = (gear(f[:, :, 0], f[:, :, 2])[0] >= 1000) & (x[:, 0, 13] == 0)
    t = d.seconds.to_numpy()
    keys = ["series", "demo", "round"]
    first = t == d.groupby(keys).seconds.transform("min").to_numpy()
    a = (x[:, :, 5] > 0).reshape(n, 2, 5).sum(2)
    diff = a[:, 0] - a[:, 1]
    y = d.win.to_numpy()
    w = weights(d)
    check = pd.read_csv(OUT / "weightgate.csv")
    scopes = dict(all=gate, first=first, later=~first, late=t >= 60)
    for b in np.unique(t[gate] // 30):
        scopes[f"band_{30 * b}"] = t // 30 == b
    states = dict(all=gate, even=diff == 0, T_lead=diff > 0, CT_lead=diff < 0)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        with np.load(OUT / f"weightmix-{split}-local.npz") as fits:
            preds = {
                k: np.clip(ref + 0.5 * (fits[k] - old), 0, 1)
                for k in ("series", "map_within", "joint_within", "joint_shuffle")
            }
        preds["offset"] = expit(logit(ref.clip(1e-7, 1 - 1e-7)) + 0.025)
        for name, p in preds.items():
            gain = (y - ref) ** 2 - (y - p) ** 2
            target = check.query("split==@split and model==@name and gate=='opening'").gain.iloc[0]
            np.testing.assert_allclose(w[gate] @ gain[gate], target, atol=1e-10, rtol=0)
            for label, scope in scopes.items():
                for state, mask in states.items():
                    q = gate & scope & mask
                    if not q.any():
                        continue
                    z = d[q]
                    wins, clock, shifted, g = np.average(np.stack([y, ref, p, gain])[:, q], axis=1, weights=w[q])
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            scope=label,
                            alive=state,
                            windows=len(z),
                            rounds=len(z.drop_duplicates(keys)),
                            series=z.series.nunique(),
                            mass=w[q].sum(),
                            t_win=wins,
                            clock=clock,
                            shifted=shifted,
                            gain=g,
                            contribution=w[q] @ gain[q],
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "gatetime.csv", index=False)


if __name__ == "__main__":
    main()

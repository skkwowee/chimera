"""First equipment call per CT in each round, calibration and coverage.
Predictions target next opening gear above 2,000. Count time until the
next round starts. One early miss counts even if a later update changes.
"""

import numpy as np
import pandas as pd
from fusegear16 import inputs, labels
from gapcall16 import choose
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, live, at, ix, _, _, _, _ = inputs()
    truth = labels(ix, r, tick, at)[:, :, 0]
    carry = np.load(OUT / "fusecarry-local.npy").reshape(-1, 5, 7)
    delay = carry[np.searchsorted(carry[:, 0, 0], r), 0, 2]
    with np.load(OUT / "fuseclock-local.npz") as z:
        end = z["end"][np.searchsorted(z["r"], r)]
    lead = (end + delay) / 64 - age
    assert (lead > 0).all()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        i, j = np.where(live[use, 5:])
        j += 5
        key = idx[i] * 10 + j
        y = truth[use][i, j]
        sec = age[use][i]
        with np.load(OUT / f"fusegear-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, tick[use]), (z["r"], z["tick"]))
            for model in ("econ", "place", "full"):
                p = z[model][i, j, 0]
                for cut in (0.5, 0.7, 0.8, 0.9):
                    sel = choose(key, sec, p >= cut)
                    h = y[sel]
                    if not len(sel):
                        continue
                    q = setup(d, idx[i[sel]])(h.astype(float))
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            cut=cut,
                            eligible=len(np.unique(key)),
                            events=len(np.unique(key[y])),
                            calls=len(sel),
                            correct=h.sum(),
                            false=(~h).sum(),
                            rate=h.mean(),
                            low=q["low"],
                            high=q["high"],
                            forecast=p[sel].mean(),
                            age=np.median(sec[sel]),
                            lead=np.median(lead[use][i[sel]]),
                            rounds=len(np.unique(idx[i[sel]])),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusechance.csv", index=False)
    print(out.query("model=='place'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

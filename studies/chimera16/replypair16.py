"""Descriptive development audit of return damage, including victims who later die.

First untied nonlethal index hits retained from hitreply16's first-hit sample.
Prior and post windows are 1..32 ticks from impact, excluding the impact tick.
Counts are victim-window observations, potentially clustered within rounds.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "retaliate-local.npz") as cache:
        e = cache["event"]
        assert e.shape == (len(d), 10, 6)
        r, j = np.where((e[..., 3] > 0) & (e[..., 5] == 0))
        a = cache["answer"][r, j]
    age, i, _, hp, _, _ = e[r, j].T
    assert ((age > 32) & (age <= 96) & (i // 5 != j // 5) & (h[r, -1, j, 5] <= hp)).all()
    me = a[np.arange(len(j)), j]
    ally = (np.arange(10) != j[:, None]) & (np.arange(10) // 5 == j[:, None] // 5)
    prior = me[:, 4] > 0
    support = ((a[:, :, 4] > 0) & ally).any(1)
    reply = me[:, 1]
    alive = h[r, -1, j, 5] > 0
    # Remove already firing victims and same-tick exchanges in a sensitivity sample.
    quiet = (me[:, 3] == 0) & ~prior & (me[:, 6] == 0) & ~a[:, :, 7].any(1)
    rows = []
    for split, group in [("scored", r < n), ("extra", r >= n), ("pooled", r >= 0)]:
        for label, mask in [("all", r >= 0), ("quiet", quiet), ("firing", me[:, 3] > 0)]:
            for p in [0, 1]:
                for s in [0, 1]:
                    ix = group & mask & (prior == p) & (support == s)
                    if not ix.any():
                        continue
                    rows.append(
                        dict(
                            split=split,
                            sample=label,
                            prior_self=p,
                            prior_ally=s,
                            hits=ix.sum(),
                            replies=(reply[ix] > 0).sum(),
                            rate=(reply[ix] > 0).mean(),
                            first_1_6=((reply[ix] > 0) & (reply[ix] <= 6)).mean(),
                            first_7_32=(reply[ix] > 6).mean(),
                            survived=alive[ix].sum(),
                            survivor_replies=(reply[ix & alive] > 0).sum(),
                            ally_replies=((a[ix, :, 1] > 0) & ally[ix]).any(1).sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replypair.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

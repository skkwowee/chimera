"""Monazite. Check readiness assumptions with subsequent shots and kills.

Score the expected number of opposing firearm kills by a live shooter
across all five opponents through each upper tick. This expectation
can exceed one. Count any qualifying demo gunshot as a shot. Intervals
are measured from the injury. Wait uses the loaded active gun at the
cutoff. Early shots or kills remain in the audit. Development only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import REV, boot
from bastnasitetime16 import EDGES, labels
from monazitecalls16 import OUT, bank, features, kit, old, path, read, shot


def main():
    z = bank()
    t = z["t"]
    x, names = kit(t)
    state, left = features(t, x, names)
    loaded = state[:, :, 8] > 0
    fire = shot(t)

    def by_shooter(a):
        return a.reshape(len(a), 50, 4)[:, REV].reshape(len(a), 10, 5, 4).sum(2).cumsum(2)

    y = by_shooter(labels(z))
    q = by_shooter(read(z, "strict", "timer", path)["time"].astype(float))
    p = by_shooter(read(z, "strict", "integrate", old)["time"].astype(float))
    assert not y[~t["live"]].any()
    rows = []
    for idx, k in enumerate(EDGES):
        for name, m in dict(
            wait=loaded & (left > k + 1), ready=loaded & (left <= k + 1), other=t["live"] & ~loaded
        ).items():
            i, h = np.where(m)
            o = y[i, h, idx]
            a, b = q[i, h, idx], p[i, h, idx]
            loss = (a - o) ** 2
            base = (b - o) ** 2
            rows.append(
                dict(
                    tick=k,
                    state=name,
                    n=len(i),
                    shots=(fire[i, h] <= k).sum(),
                    kills=o.sum(),
                    expected=a.sum(),
                    previous=b.sum(),
                    mse=loss.mean(),
                    old=base.mean(),
                    **boot(z, i)(base - loss),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "monaziteaudit.csv", index=False, float_format="%.10f")
    print(df[df.state == "wait"].to_string(index=False))


if __name__ == "__main__":
    main()

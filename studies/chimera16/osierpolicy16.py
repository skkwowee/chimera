"""Osier. Compare two offline delayed death calls at common pauses.

The first clock either method reaches 35 percent within a round.
Require both methods to nominate one player there. Also study only
the cases where nominees differ. For a separate first-call comparison
score across all eligible rounds, treating abstention as no hit.
Clean requires no gun HP dealt or taken and no personal gun discharge
through the first second. Wrong events include deaths too early.
Strict development only. Intervals hold fits and thresholds fixed.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from osierbank16 import FILE as SENSOR
from rotateroute16 import bootstrap


def main():
    d = development()[0]
    with np.load(BANK) as f:
        r, g, clock, shot = (f[k] for k in ("r", "g", "clock", "when"))

    def read(src, k):
        with np.load(src) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[k]

    base = read(OUT / "osierscore-local.npz", "slot_late")
    mix = read(OUT / "osierprice-local.npz", "mix") - read(OUT / "osierprice-local.npz", "mix_early")
    lag = read(FILE, "lag")
    clean = np.minimum(shot, read(SENSOR, "hit").min(2)) > 64
    event = (lag > 64) & (lag <= 320)
    scores = (base, mix)
    bids = np.stack([p.max(1) for p in scores])
    who = np.stack([p.argmax(1) for p in scores])
    calls = bids >= 0.35
    rounds = np.unique(g)
    rows = []

    def earliest(z):
        a = np.flatnonzero(z)
        return a[first(g[a], clock[a], -a)]

    def audit(name, ix, a, b):
        boot = bootstrap(d, r[ix])
        for key, target in (("late", event), ("clean", event & clean), ("early", lag <= 64)):

            def result(q, k, target=target):
                out = np.zeros(len(ix), int)
                out[np.searchsorted(g[ix], g[q])] = target[q, who[k, q]]
                return out

            u, v = result(a, 0), result(b, 1)
            rows.append(
                dict(
                    scope=name,
                    task=key,
                    n=len(ix),
                    base_calls=len(a),
                    mix_calls=len(b),
                    base_hits=u.sum(),
                    mix_hits=v.sum(),
                    **boot(v - u),
                )
            )

    all_rows = earliest(g >= 0)
    np.testing.assert_array_equal(g[all_rows], rounds)
    audit("own", all_rows, *[earliest(q) for q in calls])
    joint = earliest(calls.any(0))
    audit("common", joint, joint, joint)
    diff = joint[who[0, joint] != who[1, joint]]
    audit("different", diff, diff, diff)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "osierpolicy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

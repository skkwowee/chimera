"""Citrine. Does coincident report geometry help?

Match adds solo map probes and the portion compatible with other
listeners. Personal has only solo probes. Shift and Turn change
other listeners' timings or bearings for agreement alone. All use
the same independent batched folds as Chain. Primary strict first
screen (five friendly roles plus null), Match versus Personal.
Padding preserves the same initialization. Signed angular inputs,
motion and projected static probes are kept. Bare omits both sets
of extra probes. Swap moves support to a different friendly player.
Flat omits cover-specific probe channels. Direct changes the output
normalization. No inferred points shown in review.
"""

import numpy as np
from citrinecone16 import BANK
from citrinenet16 import OUT, Race, dense, features, run

MAIN = ("match", "personal", "shift", "turn", "bare", "direct")
TEST = ("swap", "flat", "alone", "member")


def path(s, key):
    return OUT / f"citrinepair-{s}-{key}-local.npz"


def build(z, key):
    if "probes" not in z:
        with np.load(BANK) as f:
            for k in ("r", "tick", "side", "slot", "g"):
                np.testing.assert_array_equal(f[k], z[k])
            z["probes"] = dict(f)
    bank = z["probes"]
    solo = bank["solo"].copy()
    agree = bank[key if key in ("shift", "turn", "swap") else "match"].copy()
    if key in ("personal", "bare"):
        agree.fill(0)
    if key in ("alone", "bare"):
        solo.fill(0)
    if key in ("flat", "member"):
        for a in (solo, agree):
            a.reshape(-1, 7)[:, 2:6] = 0
    if key == "member":
        agree.fill(0)
    return np.concatenate([features(z, "chain"), dense(z, np.c_[solo, agree])], axis=2)


if __name__ == "__main__":
    run(MAIN, TEST, Race, path, build)

"""Cassiterite. Five-second player gains at equal navigation capacity.

Test firing-angle access and local cover beyond Cerussite routes.
All variants share the same input width. Predict either team's net gain by
integrating over 50 possible first kill pairs and an unresolved path.
Direct heads predict the same outcomes after pooling. Primary strict
first net score vs blank. Spectator development only.
"""

import numpy as np
from cassiteritenet16 import design
from lazulitepool16 import OUT, Pool, decode, objective, run, target

MAIN = ("line", "blank", "solo")
TEST = ("wrong", "risk", "cover", "simple", "still", "veil", "inactive", "rotate", "silent", "direct")


def path(s, k):
    return OUT / f"cassiteritepool-{s}-{k}-local.npz"


def output(b, s, k, q):
    assert q[..., :12].reshape(len(q), 6, 2).sum(2).max() <= 1.00001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Pool, target, objective, decode, MAIN, TEST, design, output, short=True)

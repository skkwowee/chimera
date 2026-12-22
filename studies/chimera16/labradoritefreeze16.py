"""Labradorite. What do updates add on the identical +32 risk set?

Refit at the same targets with friendly bodily state, anonymous view
and anonymous sound channels stopped at separate earlier clocks.
All records have the same live candidate set as at the wound. Keep
the decision age. Pool training over all decision ages. Mask no
timing class for a living helper, so a later activity flag cannot
enter the frozen model. No claim that the +32 risk set could have
been selected at the initial wound.
"""

import time

import numpy as np
import pandas as pd
import torch
from ilmenitenet16 import SEEDS, SPLITS, encode, fit, tensor
from kyanitestrip16 import features as strips
from labradoritebank16 import OUT, load

MAIN = ("now", "injury", "half", "vision", "audio")
TEST = ("body", "hear_first", "see_first", "sense", "sight16", "sound16")


def path(s, k):
    return OUT / f"labradoritefreeze-{s}-{k}-local.npz"


def align(z):
    keys = [z[k] for k in ("r", "tick", "v")]
    lookup = pd.MultiIndex.from_arrays(keys + [z["age"]])
    shift = {}
    for h in (0, 16, 32):
        u = lookup.get_indexer(pd.MultiIndex.from_arrays(keys + [np.minimum(z["age"], h)]))
        assert u.min() >= 0 and (z["age"][u] <= z["age"]).all()
        np.testing.assert_array_equal(z["live"][u], z["live"])
        for s in SPLITS:
            np.testing.assert_array_equal(z["train_" + s][:, u], z["train_" + s])
            np.testing.assert_array_equal(z["test_" + s][:, u], z["test_" + s])
        shift[h] = u
    return shift


def features(z, shift, key):
    body, eyes, ears = dict(
        now=(32, 32, 32),
        injury=(0, 0, 0),
        half=(16, 16, 16),
        vision=(32, 0, 32),
        audio=(32, 32, 0),
        body=(0, 32, 32),
        hear_first=(0, 0, 32),
        see_first=(0, 32, 0),
        sense=(32, 0, 0),
        sight16=(32, 16, 32),
        sound16=(32, 32, 16),
    )[key]
    w = z.copy()
    for k in ("actor", "prior", "profile", "team", "drift"):
        w[k] = z[k][shift[body]]
    w["team"][:, -1] = z["team"][:, -1]
    for k in ("strips", "screen"):
        w[k] = z[k][shift[eyes]]
    w["notes"] = z["notes"][shift[ears]]
    return strips(w, "strips")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    quiet = z["live"]
    shift = align(z)
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        for key in choices:
            start = time.monotonic()
            split = (z["train_" + s], z["test_" + s])
            assert not (split[0] & split[1]).any()
            args = (
                tensor(features(z, shift, key)),
                tensor(z["live"]),
                tensor(quiet),
                tensor(z["win"].astype("f")),
                tensor(encode(z)),
            )
            p = torch.stack([fit(*args, split, "owner", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :91].sum(1), 1, atol=2e-6)
            q = p[:, :90].reshape(-1, 5, 3, 6)
            assert not q[~z["live"]].any() and not q[:, :, 1:][~quiet].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], age=z["age"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()

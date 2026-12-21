"""Recreate the held Marsh blend, then rotate actors while preserving side and time.

These are spectator forecasts on development only. The rotation applies
to the blended first-kill law. The response to each possible pair is
fixed throughout. Raw outputs never leave the local workspace.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from keelpay16 import sample
from keelvalue16 import full, join
from larchnet16 import path as reply
from marshnet16 import SPLITS, I, J, priors
from order16 import weights


def path(split):
    return OUT / f"northprior-{split}-local.npz"


def inputs(z, split):
    with np.load(reply(split, "linked")) as f:
        r = f["r"]
        response = f["cond"].astype(float)
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    p = priors(split, r).astype(float).reshape(len(r), 5, 2, 2, 50).sum(3)
    old = p[:, 0]
    smooth = p[:, 1]
    blend = (old + smooth) / 2
    live = z["valid"][ix].reshape(-1, 10, 5).any(2)
    peer = np.where(live, rotate(live), np.arange(10))
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(np.arange(10), peer.shape))
    take = peer[:, I] * 5 + peer[:, J] % 5
    wrong = np.take_along_axis(blend, take[:, None], 2)
    np.testing.assert_allclose(wrong.reshape(-1, 4, 25).sum(2), blend.reshape(-1, 4, 25).sum(2))
    return r, ix, response, dict(old=old, smooth=smooth, blend=blend, rotate=wrong)


def forecast(mass, response):
    prob = full(join(mass[..., None] * response))
    assert prob.min() > -1.0e-6
    prob = prob.clip(min=0)
    return prob / prob.sum(1, keepdims=True)


def main():
    d = development()[0]
    z, code, _ = sample(d)
    prior = pd.read_csv(OUT / "marshmix.csv")
    for split in SPLITS:
        r, ix, response, first = inputs(z, split)
        table = {k: forecast(v, response) for k, v in first.items()}
        np.testing.assert_allclose((table["old"] + table["smooth"]) / 2, table["blend"], atol=1.0e-6)
        truth = np.eye(29)[code[ix]]
        w = weights(d.iloc[r])
        prev = prior.query(
            "split==@split and task=='sequence' and policy=='review' and ref=='larch' and model=='blend'"
        )
        for k, v in table.items():
            loss = w @ np.square(truth - v).sum(1)
            if k in ("old", "blend"):
                np.testing.assert_allclose(loss, prev["base" if k == "old" else "score"].item(), atol=1.0e-8)
            print(split, k, len(r), loss, flush=True)
        np.savez(path(split), r=r, **table, **{"edge_" + k: v for k, v in first.items()})


if __name__ == "__main__":
    main()

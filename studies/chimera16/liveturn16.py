"""Compare sound responses only where both orientations belong to living listeners."""

import numpy as np
from history16 import OUT
from noiseorder16 import evaluate, main, make, past


def builder(h, state, full):
    history = past(h, state, full)["history"]
    gun, fire = make(h, survivors=True)
    event = np.load(OUT / "demosound-local.npz")["events"]
    activity, step = make(h, event, survivors=True)
    np.testing.assert_allclose(gun, activity[:, :6])
    live = h[:, -4:, :, 5] > 0
    alive = live[:, 1:].reshape(len(h), 3, 2, 5).mean((1, 3))
    base = np.c_[history, activity, alive, fire["range"], step["range"]]
    return dict(base=base, **{k: np.c_[base, fire[k], step[k]] for k in ("response", "prior", "peer")})


if __name__ == "__main__":
    main(builder, "liveturn")
    evaluate("liveturn", [("counts", "response"), ("base", "response"), ("prior", "response"), ("peer", "response")])

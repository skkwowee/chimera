"""Compare one-, three- and four-second intermediate targets under matched training."""

import numpy as np
import torch
from equal15 import extra
from scene15 import main
from timing15 import Timing, penalties
from transitions15 import targets

MODES = ("one", "three", "four")


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, idx = targets(d, h, r)
    linked = idx >= 0
    early = {}
    previous = np.zeros_like(states[:, :, 0], dtype=bool)
    for mode, sec in zip(("one", "two", "three", "four", "five"), range(1, 6), strict=True):
        lost = np.zeros_like(previous)
        lost[linked] = (h[linked, -1, :, 5] > 0) & (h[idx[linked], 6 + 2 * sec, :, 5] <= 0)
        assert not (previous & ~lost).any()
        if sec in (2, 5):
            np.testing.assert_array_equal(lost, states[:, :, int(sec == 5)] == 0)
        previous = lost
        early[mode] = torch.tensor(lost, device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            individual, team = penalties(outputs, inputs[2][batch], model.early, labels[batch], early[mode][batch])
            return value + 0.5 * individual + 0.25 * team

        return apply

    return objective


if __name__ == "__main__":
    main("splittime", MODES, extra=setup(), factory=Timing, save_players=True)

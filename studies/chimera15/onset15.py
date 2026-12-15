"""Predict each player's movement over five successive one-second intervals."""

import numpy as np
import torch
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from torch.nn import functional as F
from transitions15 import targets

MODES = ("permuted", "motion", "switch")


class Onset(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.motion = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 5))

    def readout(self, c, z, valid):
        if self.training:
            self.future = self.motion(z)
        return super().readout(c, z, valid)


def targets_motion(d, h, r):
    _, idx = targets(d, h, r)
    i = np.flatnonzero(idx >= 0)
    states = np.full((len(d), 10, 5), -1, dtype=np.int64)
    hist = h[idx[i], 6:17:2]
    active = hist[..., 5] > 0
    assert not (~active[:, :-1] & active[:, 1:]).any()
    move = np.linalg.norm(np.diff(hist[..., :3], axis=1), axis=-1) >= 100
    states[i] = np.where(active[:, 1:], move.astype(int), -1).transpose(0, 2, 1)
    past = np.linalg.norm(h[:, -1, :, :3] - h[:, -3, :, :3], axis=-1) >= 100
    switches = np.where(
        states >= 0, states != np.concatenate([past[:, :, None], states[:, :, :-1]], axis=2), -1
    ).astype(np.int64)
    return states, switches


def setup():
    from features14 import development

    states, switches = targets_motion(*development()[:3])
    # Move complete trajectories only among players who remain active for all five seconds.
    permuted = states.copy()
    teams = permuted.reshape(-1, 5, 5)
    rng = np.random.default_rng(1515)
    for team in teams:
        slots = np.flatnonzero(team[:, -1] >= 0)
        if len(slots) > 1:
            team[slots] = team[rng.permutation(slots)]
    np.testing.assert_array_equal(states >= 0, permuted >= 0)
    np.testing.assert_array_equal(teams.sum(1), states.reshape(-1, 5, 5).sum(1))

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")
        labels = torch.tensor(dict(motion=states, permuted=permuted, switch=switches)[mode], device="cuda")

        def apply(model, batch, cost, t, players, outputs):
            y = labels[batch]
            known = y >= 0
            err = F.binary_cross_entropy_with_logits(model.future, y.clamp_min(0).float(), reduction="none")
            return base(model, batch, cost, t, players, outputs) + 0.25 * (err * known).sum((1, 2)) / known.sum(
                (1, 2)
            ).clamp_min(1)

        return apply

    return objective


if __name__ == "__main__":
    main("onset", MODES, extra=setup(), factory=Onset, save_players=True, metrics_name="onset_training")

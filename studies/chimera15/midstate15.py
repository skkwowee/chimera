"""Add a two-second player state task under the same latent scene as five seconds."""

import torch
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from transitions15 import shuffled, targets

MODES = ("control", "scrambled", "early", "paired")


class Midstate(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.middle = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 20))

    def readout(self, c, z, valid):
        if self.training:
            self.mid = self.middle(z).reshape(-1, 10, 4, 5).transpose(1, 2).log_softmax(-1)
        return super().readout(c, z, valid)


def selected(logp, labels):
    return logp.gather(-1, labels.clamp_min(0)[:, None, :, None].expand(-1, 4, -1, 1)).squeeze(-1)


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, _ = targets(d, h, r)
    early = torch.tensor(states[:, :, 0], device="cuda")
    scrambled = torch.tensor(shuffled(states)[:, :, 0], device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            if mode == "control":
                return value
            _, prior, logp = outputs
            truth = (scrambled if mode == "scrambled" else early)[batch]
            valid = truth >= 0
            conditional = prior[:, :, None]
            if mode == "paired":
                # Score joint time labels by the chain rule; forecasts never see a future state.
                conditional = (conditional + selected(logp, labels[batch])).log_softmax(1)
            lp = (conditional + selected(model.mid, truth)).logsumexp(1)
            return value - 0.25 * (lp * valid).sum(1) / valid.sum(1).clamp_min(1)

        return apply

    return objective


if __name__ == "__main__":
    main("midstate", MODES, extra=setup(), factory=Midstate, save_players=True)

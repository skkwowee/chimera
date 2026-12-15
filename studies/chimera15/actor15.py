"""Associate recent movement with its actor and estimate each actor's effect on the forecast."""

import numpy as np
import torch
from counts15 import outcomes
from fineplayer15 import objective
from scene15 import SEEDS, Scene, main
from sequence15 import Change
from swing15 import DEST, load_forecasts
from torch import nn

MODES = ("exchange", "aligned", "local", "shared")


def behavior(x):
    # Two seconds of observed half-second steps, turn magnitude, and posture.
    recent = x[:, -5:]
    turn = recent[..., 3:5].diff(dim=1).norm(dim=-1, keepdim=True)
    steps = recent[:, 1:]
    a = torch.cat([steps[..., 18:19], steps[..., 17:18].abs(), turn, steps[..., 10:13]], -1)
    a = a.transpose(1, 2).reshape(-1, 2, 5, 24)
    return a - a.mean(2, keepdim=True)


class Actor(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        with torch.random.fork_rng(devices=[]):
            self.effect = nn.Linear(64, 3 * 4 * 24, bias=False)
            nn.init.zeros_(self.effect.weight)
        self.rotation = 0

    def forward(self, c, x, alive):
        self.actions = behavior(x)
        return super().forward(c, x, alive)

    def coefficients(self, z):
        return self.effect(z).reshape(-1, 2, 5, 3, 4, 24)

    def readout(self, c, z, valid):
        prior = Change.readout(self, c, z, valid).view(-1, 4).log_softmax(1)
        raw = self.states(z).reshape(-1, 10, 4, 5).transpose(1, 2)
        rotation = self.rotation
        if self.mode == "exchange":
            rotation = (self.training_epoch % 4) + 1 if self.training else 1
        a = self.actions.roll(rotation, 2)
        coeff = self.coefficients(z)
        parts = (coeff * a[:, :, :, None, None, :]).sum(-1)
        own, team, other = parts.unbind(3)
        shift = torch.zeros_like(own)
        if self.mode != "shared":
            shift = shift + own
        if self.mode != "local":
            shift = shift + (team.sum(2, keepdim=True) - team) / 4 + other.mean(2, keepdim=True).flip(1)
        shift = shift.reshape(-1, 10, 4).transpose(1, 2) * valid.all(1)[:, None, None]
        logp = torch.cat([(raw[..., 0] + shift)[..., None], raw[..., 1:]], -1).log_softmax(-1)
        return (prior.exp().unsqueeze(-1) * outcomes(logp[..., 0].exp() * valid[:, None, :])).sum(1), prior, logp


def check():
    torch.manual_seed(15)
    x = torch.randn(4, 17, 10, 76)
    c = torch.randn(4, 55)
    v = torch.ones(4, 10, dtype=torch.bool)
    v[0, 1] = False
    order = [1, 3, 2, 0, 4, 9, 8, 7, 5, 6]
    for mode in MODES:
        model = Actor(mode).eval()
        model.training_epoch = 0
        q = model(c, x, v)[0]
        q[:, 1].sum().backward()
        assert model.effect.weight.grad.abs().sum() > 0
        with torch.no_grad():
            model.effect.weight.normal_(std=0.012)
            p = model(c, x, v)[0]
            torch.testing.assert_close(p[0], q[0])
            if mode != "exchange":
                torch.testing.assert_close(p, model(c, x[:, :, order], v[:, order])[0])
            if mode == "aligned":
                model.rotation = 1
                torch.testing.assert_close(p[0], model(c, x, v)[0][0], rtol=0, atol=0)
                other = Actor("exchange").eval()
                other.load_state_dict(model.state_dict())
                torch.testing.assert_close(model(c, x, v), other(c, x, v))
    print("Actor checks passed", flush=True)


def run(prefix="actor", factory=Actor, modes=MODES, seeds=SEEDS, batch_size=384):
    d, _, _ = load_forecasts()
    for mode in modes:
        swapped = np.full((len(seeds), len(d), 3), np.nan)

        @torch.no_grad()
        def audit(model, inputs, frame, y, train, test, seed, swapped=swapped):
            if model.mode == "exchange":
                return
            for b in torch.tensor(test, device="cuda").split(batch_size):
                results = []
                for k in range(1, 5):
                    model.rotation = k
                    results.append(model(*(a[b] for a in inputs))[0])
                swapped[seed, b.cpu().numpy()] = torch.stack(results).mean(0).cpu().numpy()
            model.rotation = 0

        main(
            prefix,
            (mode,),
            seeds=seeds,
            extra=objective,
            factory=factory,
            save_players=True,
            after_fit=audit,
            metrics_name=f"{prefix}_training_{mode}",
        )
        if mode != "exchange":
            np.testing.assert_allclose(swapped.sum(-1), 1, atol=1e-5)
            np.save(DEST / f"{prefix}-swap-{mode}.npy", swapped)


if __name__ == "__main__":
    check()
    run()

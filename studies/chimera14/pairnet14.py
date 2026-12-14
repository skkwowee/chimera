"""Learn a shared encoding for each opposing pair before pooling into player histories."""

import numpy as np
import torch
from coordinate14 import no_map
from features14 import OUT
from joint14 import Joint, main
from torch import nn

STAGES = (2, 5, 8, 12)
WIDTH = 10


def pair_inputs(d, h, r, device):
    return assemble(d, h, r, device, np.load(OUT / "edges.npy"))


def fresh_inputs(d, h, r, device):
    from edges14 import distances

    return assemble(d, h, r, device, distances(d, h, r))


def assemble(d, h, r, device, edges):
    c, x, alive = no_map(d, h, r, device)
    nav = torch.as_tensor(edges, device=device)
    assert nav.shape == (len(d), 5, 5, 5)
    both = torch.cat([nav, nav.transpose(2, 3)], 2)
    return c, torch.cat([x[:, -5:], both], -1), alive


class PairNet(Joint):
    def __init__(self, kind, width, context_size, horizons=False, *, current=False):
        assert width >= 81
        super().__init__(kind, width - 5 + 24, context_size, horizons)
        self.current = current
        self.partner = nn.Sequential(nn.Linear(5 * WIDTH, 32), nn.SiLU(), nn.Linear(32, 12), nn.SiLU())

    def messages(self, x, alive):
        batch = len(x)
        players = x[..., :76].reshape(batch, 5, 2, 5, 76)
        self_view = players.unsqueeze(4)
        other = players.flip(2).unsqueeze(3)
        delta = (other[..., :3] - self_view[..., :3]) * x.new_tensor([2.0, 2.0, 0.6])
        dist = delta.norm(dim=-1)
        bearing = delta / dist[..., None].clamp_min(0.01)
        route = x[..., -5:].reshape(batch, 5, 2, 5, 5).clamp_max(3)
        z = torch.stack(
            [
                route,
                dist,
                route - dist / 1.5,
                delta[..., 2],
                (self_view[..., 15:18] * bearing).sum(-1),
                (other[..., 15:18] * bearing).sum(-1),
                (self_view[..., 3:5] * other[..., 3:5]).sum(-1),
                other[..., 6].expand_as(route),
                other[..., 18].expand_as(route),
                other[..., 11].expand_as(route),
            ],
            -1,
        )
        if self.current:
            z = z[:, -1:].expand_as(z)
        encoded = self.partner(z.permute(0, 2, 3, 4, 1, 5).reshape(batch, 2, 5, 5, -1))
        valid = alive.reshape(batch, 2, 5)
        mask = valid.flip(1)[:, :, None, :, None]
        return self.aggregate(encoded, valid, mask)

    def aggregate(self, encoded, valid, mask):
        batch = len(encoded)
        mean = (encoded * mask).sum(3) / mask.sum(3).clamp_min(1)
        peak = encoded.masked_fill(~mask, -torch.inf).amax(3)
        return (torch.cat([mean, peak], -1) * valid[..., None]).reshape(batch, 10, 24)

    def forward(self, c, x, alive):
        msg = self.messages(x, alive)
        # Inject at the last recurrent step only.
        padded = torch.nn.functional.pad(msg[:, None], (0, 0, 0, 0, 4, 0))
        return super().forward(c, torch.cat([x[..., :-5], padded], -1), alive)


def snapshot(*args, **kwargs):
    return PairNet(*args, **kwargs, current=True)


RECIPES = {
    key: dict(kind="pool", rank_weight=0.2, exponent=1.0, model_factory=builder)
    for key, builder in [("pairSequence", PairNet), ("pairCurrent", snapshot)]
}


if __name__ == "__main__":
    main(RECIPES, "pairnet", STAGES, pair_inputs)

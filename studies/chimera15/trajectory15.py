"""Learn per-head attention biases from directed pair trajectories before pooling."""

from functools import partial

import torch
from sequence15 import Change, run
from torch import nn

MODES = ("zero", "now", "motion", "history")


def trajectories(x):
    # Samples at -8, -4, -2, -0.5 and 0 seconds relative to the observation.
    a = x[:, [0, 8, 12, 15, 16]]
    pos = a[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    delta = pos.unsqueeze(2) - pos.unsqueeze(3)
    distance = delta.norm(dim=-1)
    unit = delta / distance.clamp_min(0.01).unsqueeze(-1)
    velocity = a[..., 15:18]
    approach = (velocity.unsqueeze(3) * unit).sum(-1)
    facing = (a[..., [4, 3]].unsqueeze(3) * unit[..., :2]).sum(-1)
    same = a[..., 13].unsqueeze(2) == a[..., 13].unsqueeze(3)
    valid = a[..., 14].bool()
    pair = valid.unsqueeze(2) & valid.unsqueeze(3)
    features = torch.stack(
        [
            same,
            distance,
            (-2 * distance).exp(),
            delta[..., 2],
            approach,
            approach.transpose(2, 3),
            facing,
            facing.transpose(2, 3),
            velocity @ velocity.transpose(2, 3),
            pair,
        ],
        -1,
    )
    return features.masked_fill(~pair.unsqueeze(-1), 0).permute(0, 2, 3, 1, 4)


class Trajectory(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.edge = nn.Sequential(nn.Linear(50, 32, bias=False), nn.SiLU(), nn.Linear(32, 4, bias=False))
        nn.init.zeros_(self.edge[-1].weight)
        self.mode = mode

    def forward(self, c, x, alive):
        valid = alive.bool()
        h = self.embed(x.transpose(1, 2).flatten(0, 1))
        z = self.history(h)[1][0].reshape(len(c), 10, 64)
        e = trajectories(x)
        if self.mode == "zero":
            e = e * 0
        elif self.mode == "now":
            e[..., :-1, :] = 0
        elif self.mode == "motion":
            e[..., :4] = 0
        bias = self.edge(e.flatten(-2)).permute(0, 3, 1, 2)
        mask = bias.masked_fill(~valid[:, None, None, :], -torch.inf).flatten(0, 1)
        update = self.exchange(z, z, z, attn_mask=mask, need_weights=False)[0]
        return self.readout(c, z + update, valid)


def check():
    torch.manual_seed(15)
    c = torch.randn(4, 55)
    x = torch.randn(4, 17, 10, 76)
    x[..., 13] = torch.arange(10) // 5
    x[..., 14] = 1
    x[0, :, 1:, 14] = 0
    x[1, :, 3:7, 14] = 0
    valid = x[:, -1, :, 14].bool()
    order = [3, 4, 1, 0, 2, 8, 6, 5, 9, 7]
    for mode in MODES:
        model = Trajectory(76, 55, 17, True, mode=mode).eval()
        ref = Change(76, 55, 17, True).eval()
        ref.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("edge.")})
        torch.testing.assert_close(model(c, x, valid), ref(c, x, valid))
        nn.init.normal_(model.edge[-1].weight, std=0.1)
        y = model(c, x, valid)
        torch.testing.assert_close(y, model(c, x[:, :, order], valid[:, order]))
        y.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert bool(model.edge[-1].weight.grad.abs().sum() > 0) == (mode != "zero")
    print("Pair tests passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, k) for k in MODES],
        seeds=(315, 415, 515),
        prefix="trajectory",
        table="trajectory",
        factories={k: partial(Trajectory, mode=k) for k in MODES},
    )

"""Compare duration weights and competition for each player's previous location."""

import sys

import torch
from pairflow15 import Messages
from partnernav15 import augment
from partnerpath15 import geometry
from steady15 import main
from steadyassign15 import FRESH
from torch import nn

MODES = ("moving", "base", "round", "weighted")


def footprint(x, alive):
    # For each historical spot, measure how close each current player is and
    # their share of the team proximity there, allowing unoccupied space.
    p = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    now = p[:, -1]
    cols = []
    for time in (0, 6, 12):
        gap = (p[:, time, :, None] - now[:, None]).norm(dim=-1)
        near = (-gap / 0.4).exp() * alive[:, None, :] * alive[:, :, None]
        total = near.reshape(len(x), 10, 2, 5).sum(-1)
        share = near / (0.15 + total.repeat_interleave(5, dim=2))
        cols.extend([near, share])
    return torch.stack(cols, -1)


def view(original, mode, paths):
    c, x, a = augment(original, mode, paths)
    z = torch.cat([footprint(v, m) for v, m in zip(original[1].split(512), a.split(512))])
    if mode in ("base", "weighted"):
        z.zero_()
    edge = torch.cat([x[:, 0, :, 76:].reshape(len(x), 10, 10, 18), z], -1)
    return c, torch.cat([x[:, :, :, :76], edge.reshape(len(x), 1, 10, -1)], -1), a


class Coverage(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.edge[0] = nn.Linear(24, 24)

    def messages(self, x, alive):
        e = x[:, -1, :, 76:].reshape(len(x), 10, 10, 24)
        z = self.edge(e)
        link = self.links[None] & alive[:, None, None, :] & alive[:, None, :, None]
        weight = link * (0.1 + e[:, None, :, :, 2])
        msg = (weight[..., None] * z[:, None]).sum(3) / weight.sum(3, keepdim=True).clamp_min(0.1)
        return self.project(msg.transpose(1, 2).reshape(len(x), 10, 32))


def run(transfer, test):
    from features14 import development

    if test:
        x = torch.randn(7, 17, 10, 76)
        a = torch.rand(7, 10) > 0.3
        a[:, [0, 5]] = True
        c = torch.randn(7, 55)
        path = torch.rand(7, 3, 10, 10)
        idx = [2, 0, 3, 1, 4, 9, 5, 8, 7, 6]
        for mode in MODES:
            net = Coverage(mode).eval()
            score = net(*view((c, x, a), mode, path))
            torch.testing.assert_close(
                score, net(*view((c, x[:, :, idx], a[:, idx]), mode, path[:, :, idx][:, :, :, idx]))
            )
            score.sum().backward()
            assert all(torch.isfinite(v.grad).all() for v in net.parameters())
        assert (footprint(x, a)[..., 1::2].reshape(7, 10, 2, 5, 3).sum(3) <= 1).all()
        paths = None
    else:
        d, h, r, _ = development()
        paths = torch.tensor(geometry(d, h, r), device="cuda") / 1000
    main(
        transfer,
        test,
        lambda original, mode: view(original, mode, paths),
        MODES,
        study="footprint",
        seeds=FRESH,
        factory=Coverage,
        uniform_modes=("moving", "base"),
    )


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("footprint", MODES))
    else:
        run(transfer, "--test" in sys.argv)

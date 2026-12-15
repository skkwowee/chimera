"""Feed scene-specific predicted movement combinations into individual activity odds."""

import torch
from counts15 import outcomes
from fineplayer15 import objective
from scene15 import Scene, main
from sequence15 import Change
from torch import nn

MODES = ("own", "peers", "other", "context", "frozenpath")


class Context(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.table = nn.Parameter(torch.zeros(2, 4, 4))
        i = torch.arange(10)
        same = i[:, None] // 5 == i[None, :] // 5
        self.register_buffer("edges", torch.stack([same & ~torch.eye(10, dtype=torch.bool), ~same]))

    def adjust(self, p, valid):
        if self.mode == "frozenpath":
            p = p.detach()
        mask = self.edges[None] & valid[:, None, None, :]
        w = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        a, b = w.unbind(1)
        own, other = self.table.unbind(0)
        peers = a[:, None] @ p
        rivals = b[:, None] @ p
        if self.mode == "own":
            peers = rivals = p
        left = ((p @ own) * peers).sum(-1)
        right = ((p @ other) * rivals).sum(-1)
        if self.mode == "peers":
            return left
        if self.mode == "other":
            return right
        return left + right

    def readout(self, c, z, valid):
        prior = Change.readout(self, c, z, valid).view(-1, 4).log_softmax(1)
        raw = self.states(z).reshape(-1, 10, 4, 5).transpose(1, 2)
        move = raw[..., 1:]
        shift = self.adjust(move.softmax(-1), valid)
        logp = torch.cat([(raw[..., 0] + shift)[..., None], move], -1).log_softmax(-1)
        inactive = logp[..., 0].exp() * valid[:, None, :]
        return (prior.exp().unsqueeze(-1) * outcomes(inactive)).sum(1), prior, logp


def check():
    torch.manual_seed(1515)
    c = torch.randn(5, 55)
    z = torch.randn(5, 10, 64)
    v = torch.rand(5, 10) > 0.3
    v[0] = False
    v[0, 0] = True
    order = [1, 4, 3, 2, 0, 8, 6, 9, 7, 5]
    for mode in MODES:
        model = Context(mode).eval()
        torch.testing.assert_close(model.readout(c, z, v), Scene.readout(model, c, z, v))
        with torch.no_grad():
            model.table.normal_()
        q, prior, lp = model.readout(c, z, v)
        torch.testing.assert_close(model.readout(c, z[:, order], v[:, order]), (q, prior, lp[:, :, order]))
        torch.testing.assert_close(q, model.readout(c, z.masked_fill(~v[..., None], 99), v)[0])
        p = torch.rand(5, 4, 10, 4, requires_grad=True)
        adj = model.adjust(p, v)
        if mode != "own":
            assert (adj[0, :, 0] == 0).all()
        grad = torch.autograd.grad((adj * v[:, None]).sum(), p, allow_unused=True)[0]
        assert (grad is None) == (mode == "frozenpath")
        if grad is not None:
            assert torch.isfinite(grad).all() and not grad.transpose(1, 2)[~v].any()
    print("Movement context checks passed", flush=True)


if __name__ == "__main__":
    check()
    main("movecontext", MODES, extra=objective, factory=Context, save_players=True)

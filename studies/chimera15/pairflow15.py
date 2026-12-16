"""Learn directed teammate and opponent messages from how each player changes proximity."""

import sys

import torch
from sequence15 import Change
from steady15 import main
from steadyassign15 import FRESH
from torch import nn

MODES = ("moving", "static", "mate", "rival", "peer", "zero")


def edges(x):
    # The offset used on Vertigo cancels within a window.
    p = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    now = p[:, -1]
    src = now[:, :, None]
    dst = now[:, None]

    def norm(z):
        return z.norm(dim=-1)

    gap = norm(src - dst)
    cols = [gap, (src - dst)[..., 2].abs(), torch.exp(-gap)]
    for t in (0, 8, 14):
        a = p[:, t, :, None]
        b = p[:, t, None]
        then = norm(a - b)
        # Separate motion of the focal player and the other player.
        left = norm(src - b)
        right = norm(a - dst)
        cols.extend([then - gap, then - left, then - right, norm(src - a).expand_as(gap), norm(dst - b).expand_as(gap)])
    return torch.stack(cols, -1).clamp(-5, 5)


def view(original, mode):
    c, x, alive = original
    e = torch.cat([edges(chunk) for chunk in x.split(512)])
    if mode == "static":
        e[..., 3:] = 0
    assert e.shape == (len(x), 10, 10, 18) and torch.isfinite(e).all()
    return c, torch.cat([x[:, -1:], e.reshape(len(x), 1, 10, -1)], -1), alive


class Messages(Change):
    def __init__(self, mode):
        super().__init__(76, 55, 1, True)
        self.mode = mode
        self.edge = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 16), nn.Tanh())
        self.project = nn.Linear(32, 64, bias=False)
        team = torch.arange(10) // 5
        same = team[:, None] == team[None]
        self.register_buffer("links", torch.stack([same & ~torch.eye(10, dtype=torch.bool), ~same], 0))

    def messages(self, x, alive):
        e = x[:, -1, :, 76:].reshape(len(x), 10, 10, 18)
        z = self.edge(e)
        link = self.links[None] & alive[:, None, None, :] & alive[:, None, :, None]
        if self.mode == "mate":
            link[:, 1] = False
        if self.mode == "rival":
            link[:, 0] = False
        if self.mode == "zero":
            link[:] = False
        weight = link * (0.1 + e[:, None, :, :, 2])
        msg = (weight[..., None] * z[:, None]).sum(3) / weight.sum(3, keepdim=True).clamp_min(0.1)
        msg = msg.transpose(1, 2).reshape(len(x), 10, 32)
        if self.mode == "peer":
            live = alive.reshape(-1, 5)
            order = torch.argsort((~live).long(), dim=1, stable=True)
            index = order.gather(1, live.long().cumsum(1) % live.sum(1, keepdim=True).clamp_min(1))
            msg = msg.reshape(-1, 5, 32).gather(1, index[..., None].expand(-1, -1, 32)).reshape(len(x), 10, 32)
        return self.project(msg) * alive[..., None]

    def forward(self, c, x, alive):
        valid = alive.bool()
        h = self.embed(x[:, -1:, :, :76].transpose(1, 2).flatten(0, 1))
        z = self.history(h)[1][0].reshape(len(c), 10, 64) + self.messages(x, valid)
        z = z + self.exchange(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
        return self.readout(c, z, valid)


def check():
    torch.manual_seed(15)
    c = torch.randn(32, 55)
    x = torch.randn(32, 17, 10, 76)
    alive = torch.rand(32, 10) > 0.4
    alive[:, 0] = True
    alive[0, 1:] = False
    order = [2, 1, 4, 0, 3, 9, 5, 8, 6, 7]
    torch.testing.assert_close(edges(x[:, -1:].expand_as(x))[..., 3:], torch.zeros(32, 10, 10, 15))
    for mode in MODES:
        model = Messages(mode).eval()
        inp = view((c, x, alive), mode)
        y = model(*inp)
        assert not model.messages(inp[1], alive)[0].any()
        if mode != "peer":
            torch.testing.assert_close(y, model(*view((c, x[:, :, order], alive[:, order]), mode)))
        perturbed = x.clone()
        perturbed.transpose(1, 2)[~alive] = 100
        torch.testing.assert_close(y, model(*view((c, perturbed, alive), mode)))
        y.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Checked edge symmetry, stationary players, inactive masks and gradients")


if __name__ == "__main__":
    test = "--test" in sys.argv
    transfer = "--maps" in sys.argv
    if test:
        check()
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, test, study=("pairflow", MODES))
    else:
        main(transfer, test, view, MODES, study="pairflow", seeds=FRESH, factory=Messages)

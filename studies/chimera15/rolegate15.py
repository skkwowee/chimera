"""Test learned products between player geometry and motion, centered within each side."""

import sys

import torch
from sequence15 import Change
from steady15 import main
from steadyassign15 import FRESH
from steadyspace15 import view
from torch import nn

MODES = ("moving", "peer", "global", "uncentered", "zero")


def centered(z, live):
    mean = (z * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)
    return (z - mean) * live, mean


class Product(Change):
    def __init__(self, mode):
        super().__init__(76, 55, 1, True)
        self.mode = mode
        self.geometry = nn.Sequential(nn.Linear(22, 32), nn.LayerNorm(32), nn.Tanh())
        self.motion = nn.Sequential(nn.Linear(45, 32), nn.LayerNorm(32), nn.Tanh())
        self.combine = nn.Linear(32, 64, bias=False)

    def product(self, x, alive):
        v = x[:, -1]
        live = alive.bool().reshape(-1, 2, 5, 1)
        a = self.geometry(torch.cat([v[..., :6], v[..., 19:35]], -1)).reshape(-1, 2, 5, 32)
        b = self.motion(torch.cat([v[..., 15:19], v[..., 35:]], -1)).reshape(-1, 2, 5, 32)
        da, ma = centered(a, live)
        db, mb = centered(b, live)
        if self.mode == "peer":
            mask = live.squeeze(-1)
            order = torch.argsort((~mask).long(), dim=2, stable=True)
            other = order.gather(2, mask.long().cumsum(2) % mask.sum(2, keepdim=True).clamp_min(1))
            db = db.gather(2, other[..., None].expand_as(db))
        if self.mode == "global":
            return ma * mb * live
        if self.mode == "uncentered":
            return a * b * live
        if self.mode == "zero":
            return da * db * 0
        return da * db

    def forward(self, c, x, alive):
        valid = alive.bool()
        h = self.embed(x[:, -1:].transpose(1, 2).flatten(0, 1))
        z = self.history(h)[1][0].reshape(len(c), 10, 64)
        z = z + self.combine(self.product(x, alive).reshape(len(c), 10, 32))
        z = z + self.exchange(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
        return self.readout(c, z, valid)


def check():
    torch.manual_seed(15)
    c = torch.randn(32, 55)
    x = torch.randn(32, 1, 10, 76)
    a = torch.rand(32, 10) > 0.3
    a[:, 0] = True
    a[0, 1:] = False
    perm = [2, 0, 1, 4, 3, 6, 9, 7, 8, 5]
    for mode in MODES:
        model = Product(mode).eval()
        y = model(c, x, a)
        assert torch.isfinite(y).all()
        if mode != "peer":
            torch.testing.assert_close(y, model(c, x[:, :, perm], a[:, perm]))
        if mode in ("moving", "peer", "zero"):
            assert not model.product(x, a)[0].any()
        if mode == "zero":
            plain = Change(76, 55, 1, True).eval()
            plain.load_state_dict({k: v for k, v in model.state_dict().items() if k in plain.state_dict()})
            torch.testing.assert_close(y, plain(c, x, a))
        y.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Product checks passed", flush=True)


if __name__ == "__main__":
    test = "--test" in sys.argv
    transfer = "--maps" in sys.argv
    if test:
        check()
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, test, study=("rolegate", MODES))
    else:
        main(
            transfer,
            test,
            lambda original, mode: view(original, "moving"),
            MODES,
            study="rolegate",
            seeds=FRESH,
            factory=Product,
        )

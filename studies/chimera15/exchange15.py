"""Compare which player histories the late attention layer may use."""

from functools import partial

import torch
from sequence15 import Change, run

MODES = ["others", "own", "opposing", "balanced", "contrast", "peers"]


class Exchange(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.mode = mode
        s = torch.arange(10)
        self.register_buffer("team", s[:, None] // 5 == s[None, :] // 5, persistent=False)
        self.register_buffer("identity", torch.eye(10, dtype=torch.bool), persistent=False)

    def message(self, z, valid, edges):
        allowed = edges[None] & valid[:, None, :]
        present = allowed.any(2, keepdim=True)
        safe = allowed | (~present & self.identity[None])
        blocked = (~safe).repeat_interleave(self.exchange.num_heads, dim=0)
        update = self.exchange(z, z, z, attn_mask=blocked, need_weights=False)[0]
        return update * present

    def forward(self, c, x, alive):
        h = self.embed(x[:, -self.frames :].transpose(1, 2).flatten(0, 1))
        z = self.history(h)[1][0].reshape(len(c), 10, 64)
        valid = alive.bool()
        if self.mode in ("balanced", "contrast"):
            own = self.message(z, valid, self.team)
            opposing = self.message(z, valid, ~self.team)
            m = (own + opposing) / 2 if self.mode == "balanced" else (own - opposing) / 2
        else:
            edges = {
                "all": torch.ones_like(self.team),
                "others": ~self.identity,
                "own": self.team,
                "opposing": ~self.team,
                "peers": self.team & ~self.identity,
            }
            m = self.message(z, valid, edges[self.mode])
        return self.readout(c, z + m, valid)


def check():
    torch.manual_seed(15)
    c = torch.randn(5, 55)
    x = torch.randn(5, 17, 10, 76)
    a = torch.ones(5, 10, dtype=torch.bool)
    a[0, 1:] = False
    a[1, :5] = False
    a[2, 2:6] = False
    order = [4, 0, 1, 2, 3, 7, 9, 5, 6, 8]
    ref = Change(76, 55, 17, True).eval()
    for mode in ["all", *MODES]:
        model = Exchange(76, 55, 17, True, mode=mode).eval()
        model.load_state_dict(ref.state_dict())
        z = model(c, x, a)
        torch.testing.assert_close(z, model(c, x[:, :, order], a[:, order]))
        if mode == "all":
            torch.testing.assert_close(z, ref(c, x, a))
        z.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Attention masks checked", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="exchange",
        table="exchange",
        factories={m: partial(Exchange, mode=m) for m in MODES},
    )

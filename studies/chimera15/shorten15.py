"""Compare player-specific and shared history truncation while fitting the selected forecast."""

import torch
from fineplayer15 import FRESH, SEEDS, objective
from scene15 import Scene, main

MODES = ("player", "team", "scene", "snapshot")


def shorten(x, mode, u):
    if mode == "scene":
        u = u[:, :1].expand(-1, 10)
    elif mode == "team":
        u = u[:, ::5].repeat_interleave(5, 1)
    elif mode not in ("player", "snapshot"):
        raise ValueError(mode)
    # 75% untouched, otherwise retain one, five or nine recent observations.
    start = torch.where(u < 0.25, 16 - 4 * (u * 12).long(), 0)
    if mode == "snapshot":
        start = torch.where(u < 0.25, 16, 0)
    time = torch.arange(17, device=x.device)[None, :, None]
    idx = torch.maximum(time, start[:, None, :])
    return x.gather(1, idx[..., None].expand_as(x))


class Short(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.rng = torch.Generator(device="cuda").manual_seed(torch.initial_seed() + 1515)

    def forward(self, c, x, alive):
        if self.training:
            u = torch.rand((len(x), 10), device=x.device, generator=self.rng)
            x = shorten(x, self.mode, u)
        return super().forward(c, x, alive)


def check():
    x = torch.arange(17)[None, :, None, None].expand(1, 17, 10, 1)
    u = torch.tensor([[0.01, 0.1, 0.2, 0.3, 0.4, 0.6, 0.5, 0.4, 0.2, 0.1]])
    for mode, expected in zip(
        MODES,
        [[16, 12, 8, 0, 0, 0, 0, 0, 8, 12], [16] * 5 + [0] * 5, [16] * 10, [16, 16, 16, 0, 0, 0, 0, 0, 16, 16]],
        strict=True,
    ):
        a = shorten(x, mode, u)
        torch.testing.assert_close(a[:, -1], x[:, -1])
        torch.testing.assert_close(a[0, 0, :, 0], torch.tensor(expected))
        assert torch.all(a.diff(dim=1) >= 0)
    print("History truncation checked", flush=True)


if __name__ == "__main__":
    check()
    main("shorten", MODES, (*SEEDS, *FRESH), extra=objective, factory=Short)

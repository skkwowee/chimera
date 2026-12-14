"""Train with random changes of horizontal coordinate system per observation."""

from functools import partial

import torch
from sequence15 import Change, run

MODES = ["identity", "translate", "rotate", "mirror", "rigid", "drop"]


def alter(x, mode, noise):
    z = x.clone()
    angle = (
        noise[:, 0, None, None] * 6.283185307179586
        if mode in ["rotate", "rigid"]
        else torch.zeros_like(noise[:, 0, None, None])
    )
    cosine = angle.cos()
    sine = angle.sin()
    sign = torch.where(noise[:, 1, None, None] < 0.5, -1.0, 1.0) if mode in ["mirror", "rigid"] else 1.0
    for i, j in [(0, 1), (4, 3), (15, 16), (22, 23), (28, 29)]:
        a, b = x[..., i], x[..., j] * sign
        z[..., i] = cosine * a - sine * b
        z[..., j] = sine * a + cosine * b
    if mode in ["translate", "rigid"]:
        z[..., :2] += (noise[:, None, None, 2:4] - 0.5) * x[..., 14:15]
    if mode == "drop":
        z[..., :3] *= noise[:, None, None, 0:1] > 0.5
    return z


class Augmented(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.mode = mode
        self.rng = None

    def forward(self, c, x, alive):
        if self.training:
            if self.rng is None:
                self.rng = torch.Generator(device=x.device).manual_seed(torch.initial_seed() + 1500)
            x = alter(x, self.mode, torch.rand(len(x), 4, device=x.device, generator=self.rng))
        return super().forward(c, x, alive)


def check():
    torch.manual_seed(15)
    x = torch.randn(5, 17, 10, 76)
    x[..., 14] = 1
    noise = torch.rand(len(x), 4)
    for mode in MODES:
        z = alter(x, mode, noise)
        if mode == "identity":
            torch.testing.assert_close(x, z)
        if mode != "drop":
            torch.testing.assert_close(torch.cdist(x[..., :3], x[..., :3]), torch.cdist(z[..., :3], z[..., :3]))
        for i in [3, 15, 22, 28]:
            torch.testing.assert_close(x[..., i : i + 2].norm(dim=-1), z[..., i : i + 2].norm(dim=-1))
        torch.testing.assert_close(z[..., 31:], x[..., 31:])
    print("Coordinate invariants passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="aug",
        table="aug",
        factories={m: partial(Augmented, mode=m) for m in MODES},
    )

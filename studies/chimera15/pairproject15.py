"""Encode extrapolated distance to each current player using only observed velocity."""

import sys

import torch
from pairfuture15 import run, score


def project(x):
    p = x[..., :3] * x.new_tensor([2.0, 2.0, 0.6])
    now = p[:, -1]
    src = now[:, :, None]
    dst = now[:, None]
    gap = (src - dst).norm(dim=-1)
    cols = [gap.clamp_max(5), (src - dst)[..., 2].abs().clamp_max(5), torch.exp(-gap)]
    for seconds in (1, 2, 4):
        v = (now - p[:, -1 - 2 * seconds]) / seconds
        z = dst + 5 * v[:, None]
        change = gap - (src - z).norm(dim=-1)
        along = ((src - dst) * v[:, None]).sum(-1) / gap.clamp_min(0.05)
        cols.extend(
            [
                (change * 3).clamp(-3, 3),
                (change >= 0.25).float(),
                (change <= -0.25).float(),
                (along * 5).clamp(-2, 2),
                (v.norm(dim=-1)[:, None] * 5).expand_as(gap).clamp_max(2),
            ]
        )
    return torch.stack(cols, -1)


def transform(original, mode):
    c, x, alive = original
    e = torch.cat([project(chunk) for chunk in x.split(512)])
    if mode == "static":
        e[..., 3:] = 0
    assert torch.isfinite(e).all()
    return c, torch.cat([x[:, -1:], e.reshape(len(x), 1, 10, -1)], -1), alive


def check():
    x = torch.zeros(1, 17, 10, 76)
    x[0, :, 1, 0] = torch.linspace(0.9, 0.5, 17)
    e = project(x)
    for offset in (3, 8, 13):
        torch.testing.assert_close(e[0, 0, 1, offset], torch.tensor(1.5))
        assert e[0, 0, 1, offset + 1] == 1 and e[0, 1, 0, offset + 1] == 0
    torch.testing.assert_close(project(x[:, -1:].expand_as(x))[..., 3:], torch.zeros_like(e[..., 3:]))
    print("Checked directed projection and stationary history", flush=True)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from pairprior15 import main

        score(transfer, "pairproject")
        main(transfer, "pairproject")
    else:
        check()
        run(transfer, "--test" in sys.argv, transform, "pairproject")

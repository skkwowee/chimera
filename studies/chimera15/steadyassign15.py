"""Test which parts of the motion summary must belong to the correct player."""

import sys

import torch
from steady15 import main
from steadyspace15 import view as spatial

MODES = ("moving", "static", "peer", "pooled", "noactivity", "nosocial", "notravel", "nospeed")
FRESH = (6415, 6515, 6615, 6715, 6815, 6915)


def view(original, mode):
    if mode in ("moving", "static"):
        return spatial(original, mode)
    c, x, active = original
    c = c.clone()
    x = x[:, -1:].clone()
    if mode == "notravel":
        c[:, 51:55] = 0
    elif mode == "nospeed":
        x[..., 15:19] = 0
    elif mode == "nosocial":
        x[..., 35:54] = 0
    elif mode == "noactivity":
        x[..., 54:] = 0
    elif mode in ("peer", "pooled"):
        # Retain contemporary position, pose, route and all team context.
        # Reassign the velocity, interaction and trailing summary together.
        cols = [*range(15, 19), *range(35, 76)]
        values = x[:, 0, :, cols].reshape(-1, 5, len(cols))
        live = active.reshape(-1, 5).bool()
        count = live.sum(1, keepdim=True).clamp_min(1)
        if mode == "peer":
            order = torch.argsort((~live).long(), dim=1, stable=True)
            idx = order.gather(1, live.long().cumsum(1) % count)
            new = values.gather(1, idx[:, :, None].expand_as(values))
        else:
            new = (values * live[:, :, None]).sum(1, keepdim=True) / count[:, :, None]
        new = torch.where(live[:, :, None], new, values)
        torch.testing.assert_close(new.sum(1), values.sum(1), atol=1e-5, rtol=1e-5)
        x[:, 0, :, cols] = new.reshape(-1, 10, len(cols))
    else:
        raise ValueError(mode)
    return c, x, active


def check():
    torch.manual_seed(15)
    x = torch.randn(64, 17, 10, 76)
    live = torch.rand(64, 10) > 0.35
    live[:2] = False
    live[2] = True
    c = torch.randn(64, 55)
    for mode in MODES:
        a, b, mask = view((c, x, live), mode)
        assert b.shape == (64, 1, 10, 76)
        torch.testing.assert_close(mask, live)
        torch.testing.assert_close(b[..., :15], x[:, -1:, :, :15])
        torch.testing.assert_close(b[..., 19:35], x[:, -1:, :, 19:35])
        if mode in ("peer", "pooled"):
            torch.testing.assert_close(a, c)
            torch.testing.assert_close(b[:, 0][~live], x[:, -1][~live])
            assert not torch.equal(b[2, 0, :, 54:], x[2, -1, :, 54:])
    print("Checked assignment, inactive players, and fixed inputs")


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    test = "--test" in sys.argv
    if test:
        check()
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, test, study=("steadyassign", MODES))
    else:
        main(transfer, test, view, MODES, study="steadyassign", seeds=FRESH)

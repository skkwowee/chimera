"""Separate availability of earlier profiles from the actions in those profiles."""

import sys

import torch
from habit16 import Network as Habit
from habit16 import pack_rounds as pack_rounds
from social16 import main

PROFILE = "support"
MODES = ("person", "peer", "mass", "average", "availability", "winner")


def rotate(valid):
    ids = torch.arange(10, device=valid.device).expand_as(valid)
    result = ids
    for offset in (4, 3, 2, 1):
        other = (ids // 5) * 5 + (ids + offset) % 5
        result = torch.where(valid & valid.gather(1, other), other, result)
    return result


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        row = a[idx[:, -1]]
        cur, _, ref, weight = row.split([140, 140, 140, 2], 2)
        mass = weight[:, :, 1:]
        avg = ref / mass.clamp_min(1e-8)
        if isinstance(self.mode, int):
            order = rotate((mass[:, :, 0] > 0) & (z[:, :, -1] > 0))
            if self.mode >= 16:
                order = order.argsort(1)
            other = avg.gather(1, order[:, :, None].expand_as(avg)) * mass
            # locomotion and posture, turning, route changes, health and observed flags
            bits = [1, 2, 8, 4, 4, 4, 4, 1, 1, 1, 8, 8, 8, 8]
            mask = torch.tensor([bool(self.mode & bit) for bit in bits] * 10, device=z.device)
            ref = torch.where(mask, other, ref)
        if self.mode == "peer":
            # Rotate history content among supported active players. Preserve slot-specific confidence.
            order = rotate((mass[:, :, 0] > 0) & (z[:, :, -1] > 0))
            avg = avg.gather(1, order[:, :, None].expand_as(avg))
            ref = avg * mass
        if self.mode == "average":
            mass = (mass > 0).float()
            ref = avg * mass
        diff = mass * cur - ref
        if self.mode == "mass":
            diff = mass * cur
        if self.mode == "availability":
            diff = diff * 0
        x = torch.cat(
            [cur.reshape(n, 10, 10, 14), diff.reshape(n, 10, 10, 14), mass.unsqueeze(2).expand(-1, -1, 10, -1)], 3
        )
        return self.encode(c, z, x)


def check():
    from social16 import peer_index

    v = torch.arange(1024)[:, None].bitwise_and(2 ** torch.arange(10)) > 0
    order = rotate(v)
    torch.testing.assert_close(order, torch.tensor(peer_index(v.numpy())))
    assert torch.equal(v.gather(1, order), v)
    print("Verified all 1024 support masks")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, audit="--audit" in sys.argv, variant=sys.modules[__name__])

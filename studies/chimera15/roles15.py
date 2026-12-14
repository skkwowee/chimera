"""Test transfer ablations with full history under team exclusions."""

from maproles15 import DROP
from sequence15 import run


def mask(inputs, name):
    c, x, live = inputs
    z = x.clone()
    z[..., list(DROP[name])] = 0
    return c, z, live


if __name__ == "__main__":
    run(
        [(17, True, 1, k) for k in DROP],
        seeds=(315, 415, 515),
        prefix="roles",
        table="roles",
        transform=mask,
    )

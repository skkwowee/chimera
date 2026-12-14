"""Nested player observation controls on development only."""

from activity14 import activity_inputs
from identity14 import RECIPES, STAGES
from joint14 import main

CHANNELS = {
    "xy": (0, 1, 13, 14),
    "xyz": (0, 1, 2, 13, 14),
    "body": (*range(6), *range(10, 15)),
    "individual": tuple(range(15)),
    "full": tuple(range(76)),
}


def mask_inputs(c, x, mode):
    assert c.shape[-1] == 55 and x.shape[-2:] == (10, 76)
    # These last four shared features use 3D travel, including in the full control.
    c[:, -4:] = 0
    keep = x.new_zeros(76)
    keep[list(CHANNELS[mode])] = 1
    x.mul_(keep)
    return c, x


if __name__ == "__main__":
    for mode in CHANNELS:

        def build(d, h, r, device, variant=mode):
            c, x, alive = activity_inputs(d, h, r, device)
            return *mask_inputs(c, x, variant), alive

        print(mode, flush=True)
        main({k: v for k, v in RECIPES.items() if k != "now"}, "dimensions_" + mode, STAGES, build)

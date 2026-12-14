"""Use player-relative movement and team offsets without absolute map coordinates."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16)
RECIPES = {
    "relativeNow": dict(kind="joint", exponent=1.0, frames=1),
    "relativePool": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2),
    "relativeStrong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
    "relativeFull": dict(kind="pool", exponent=1.0),
}


def localize(c, x):
    c = c.clone()
    c[:, 20:28] = 0
    z = x.clone()
    sine, cosine = x[..., 3], x[..., 4]
    z[..., :5] = 0
    for i in [15, 22, 28]:
        dx, dy = x[..., i], x[..., i + 1]
        z[..., i] = cosine * dx + sine * dy
        z[..., i + 1] = cosine * dy - sine * dx
    z[:, 1:, :, 3] = sine[:, 1:] * cosine[:, :-1] - cosine[:, 1:] * sine[:, :-1]
    z[:, 1:, :, 4] = cosine[:, 1:] * cosine[:, :-1] + sine[:, 1:] * sine[:, :-1]
    return c, z


def relative_inputs(d, h, r, device):
    c, x, alive = activity_inputs(d, h, r, device)
    c, z = localize(c, x)
    return c, z, alive


if __name__ == "__main__":
    main(RECIPES, "relative", STAGES, relative_inputs)

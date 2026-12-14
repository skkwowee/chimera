"""Cross explicit map indicators with global or player-relative coordinates."""

from activity14 import activity_inputs
from joint14 import main
from relative14 import localize

STAGES = (2, 3, 5, 8, 12, 16)
BASE = {
    "Now": dict(kind="joint", exponent=1.0, frames=1),
    "Pool": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2),
    "Strong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
}
RECIPES = {prefix + k: v for prefix in ["noMap", "localMap"] for k, v in BASE.items()}


def no_map(d, h, r, device):
    c, x, alive = activity_inputs(d, h, r, device)
    c[:, 20:28] = 0
    return c, x, alive


def local_map(d, h, r, device):
    c, x, alive = activity_inputs(d, h, r, device)
    _, z = localize(c, x)
    return c, z, alive


def factory(name):
    assert name in RECIPES
    return no_map if name.startswith("noMap") else local_map


if __name__ == "__main__":
    for builder in (no_map, local_map):
        main({k: v for k, v in RECIPES.items() if factory(k) is builder}, "coordinate", STAGES, builder)

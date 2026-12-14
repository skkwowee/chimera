"""Mix cross-entropy and quadratic losses and test equal-round direction weights."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
STRONG = dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1)
RECIPES = {
    "properNow": dict(kind="joint", exponent=1.0, frames=1, quadratic=0.5),
    "properPool": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2, quadratic=0.5),
    "properStrong": dict(**STRONG, quadratic=0.5),
    "properEqual": dict(**STRONG, equal_direction=True),
    "properBoth": dict(**STRONG, quadratic=0.5, equal_direction=True),
}

if __name__ == "__main__":
    main(RECIPES, "proper", STAGES, activity_inputs)

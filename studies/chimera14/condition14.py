"""Condition player interaction on game context and test learned within-side pooling."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "condition": dict(kind="condition", exponent=1.0),
    "conditionSwing": dict(kind="condition", exponent=0.5, direction_weight=0.35),
    "pool": dict(kind="pool", exponent=1.0),
    "poolSwing": dict(kind="pool", exponent=0.5, direction_weight=0.35),
    "poolShort": dict(kind="pool", exponent=1.0, frames=5),
}


if __name__ == "__main__":
    main(RECIPES, "condition", STAGES, activity_inputs)

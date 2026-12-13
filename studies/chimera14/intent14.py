"""Pool auxiliary player behavior predictions as inputs to the team forecast."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "intent": dict(kind="intent", exponent=1.0),
    "intentSwing": dict(kind="intent", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
    "intentPool": dict(kind="intentPool", exponent=1.0, frames=5),
    "intentControl": dict(kind="intentPool", exponent=1.0, frames=5, aux_weight=0.0),
    "intentHeavy": dict(kind="intentPool", exponent=1.0, frames=5, aux_weight=1.0),
}

if __name__ == "__main__":
    main(RECIPES, "intent", STAGES, activity_inputs)

"""Add a same-window, within-side behavior ranking objective to player supervision."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "rankPool": dict(kind="pool", exponent=1.0, frames=5, rank_weight=0.2),
    "rankIntent": dict(kind="intentPool", exponent=1.0, frames=5, rank_weight=0.2),
    "rankStrong": dict(kind="joint", exponent=0.5, direction_weight=0.65, aux_weight=0.1, rank_weight=0.2),
    "rankHeavy": dict(kind="intentPool", exponent=1.0, frames=5, rank_weight=0.7),
    "rankNow": dict(kind="joint", exponent=1.0, frames=1, rank_weight=0.2),
}

if __name__ == "__main__":
    main(RECIPES, "teammate", STAGES, activity_inputs)

"""Separate round endings from swing occurrence and direction while preserving endpoint scoring."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "factor": dict(kind="factor", exponent=1.0),
    "factorSwing": dict(kind="factor", exponent=0.5, direction_weight=0.35),
    "coherent": dict(kind="coherent", exponent=1.0),
    "coherentSwing": dict(kind="coherent", exponent=0.5, direction_weight=0.35),
}


if __name__ == "__main__":
    main(RECIPES, "factor", STAGES, activity_inputs)

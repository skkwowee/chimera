"""Exchange information between active players at each time step before recurrence."""

from activity14 import activity_inputs
from joint14 import main

STAGES = (2, 3, 5, 8, 12, 16)
RECIPES = {
    "earlyPool": dict(kind="earlyPool", exponent=1.0, frames=5),
    "earlyStrong": dict(kind="early", exponent=0.5, direction_weight=0.65, aux_weight=0.1),
    "earlyRank": dict(kind="earlyPool", exponent=1.0, frames=5, rank_weight=0.2),
    "earlyFull": dict(kind="earlyPool", exponent=1.0),
}

if __name__ == "__main__":
    main(RECIPES, "early", STAGES, activity_inputs)

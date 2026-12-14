"""Emphasize the probability of any swing in ongoing rounds with a proper conditional loss."""

from pairnet14 import RECIPES as PAIRS
from pairnet14 import STAGES, main, pair_inputs

RECIPES = {
    "changeCurrent": dict(**PAIRS["pairCurrent"], occurrence_weight=0.5),
    "changeSequence": dict(**PAIRS["pairSequence"], occurrence_weight=0.5),
    "changeBoth": dict(**PAIRS["pairCurrent"], occurrence_weight=0.5, direction_weight=0.35),
}

if __name__ == "__main__":
    main(RECIPES, "occurrence", STAGES, pair_inputs)

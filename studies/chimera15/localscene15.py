"""Retest masked inputs and short history in the team-excluded scene component."""

from mapscene15 import inputs
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main

if __name__ == "__main__":
    main("localscene", ("shortxyz", "xyz", "short"), (*SEEDS, *FRESH), map_transform=inputs, exclude_maps=False)

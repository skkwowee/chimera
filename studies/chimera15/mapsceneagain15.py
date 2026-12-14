"""Repeat the shared-state transfer study with the second direct-model seed block."""

from mapscene15 import MODES, inputs
from scene15 import main

if __name__ == "__main__":
    main("mapsceneagain", MODES, seeds=(2215, 2315, 2415), map_transform=inputs)

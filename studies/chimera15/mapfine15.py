"""Test the finer stable label on folds also excluding the evaluated map."""

from equal15 import extra
from mapscene15 import inputs
from scene15 import SEEDS, main

if __name__ == "__main__":
    main(
        "mapfine", ("partial",), seeds=(*SEEDS, 2215, 2315, 2415), extra=extra, map_transform=inputs, save_players=True
    )

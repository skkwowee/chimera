"""Repeat short and relative input ablations with ordinary team exclusions."""

from fineplayer15 import FRESH, SEEDS
from mapscene15 import inputs
from mapshortfine15 import objective
from scene15 import main

if __name__ == "__main__":
    main(
        "localfine",
        ("shortxyz", "short", "xyz"),
        seeds=(*SEEDS, *FRESH),
        extra=objective,
        map_transform=inputs,
        exclude_maps=False,
        save_players=True,
    )

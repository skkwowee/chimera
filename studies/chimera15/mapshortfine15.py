"""Separate the effects of history and absolute coordinates with the fine count loss."""

from equal15 import extra
from mapscene15 import inputs
from scene15 import SEEDS, main


def objective(x, h, r, mode):
    return extra(x, h, r, "partial")


if __name__ == "__main__":
    main(
        "mapshortfine",
        ("shortxyz", "short", "xyz"),
        seeds=(*SEEDS, 2215, 2315, 2415),
        extra=objective,
        map_transform=inputs,
        save_players=True,
    )

"""Repeat the selected update count and isolate corners and timing."""

from crocoiteeuclasenimesnet16 import train

if __name__ == "__main__":
    train(
        "seed",
        [
            (tag, "state history motion " + last)
            for tag, last in [("main", "corner"), ("none", "-corner"), ("wrong", "other")]
        ],
        [29, 190, 464],
        [50],
    )

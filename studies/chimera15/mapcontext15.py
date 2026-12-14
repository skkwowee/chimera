"""Map-and-team transfer with absolute coordinates removed or player-local motion."""

from ablate15 import transform
from transfer15 import main

if __name__ == "__main__":
    main(
        {"xyz": (17, True), "relative": (17, True), "relative_short": (1, True)},
        prefix="mapcontext",
        transform=lambda inputs, name: transform(inputs, name.split("_")[0]),
    )

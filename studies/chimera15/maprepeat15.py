"""Repeat matched short and long map transfer with a fresh seed block."""

from ablate15 import transform
from transfer15 import main

if __name__ == "__main__":
    main(
        {"short": (1, True), "xyz": (17, True), "full": (17, True), "shortxyz": (1, True)},
        prefix="maprepeat",
        transform=lambda inputs, name: transform(inputs, "xyz") if name.endswith("xyz") else inputs,
        seeds=(2215, 2315, 2415),
    )

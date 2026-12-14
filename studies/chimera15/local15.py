"""Repeat the coordinate comparisons with team-only exclusion and six paired seeds."""

from ablate15 import transform
from sequence15 import run

if __name__ == "__main__":
    run(
        [(frames, True, 1, kind) for frames in [1, 17] for kind in ["xyz", "relative"]],
        seeds=(15, 115, 215, 315, 415, 515),
        prefix="local",
        table="local",
        transform=transform,
    )

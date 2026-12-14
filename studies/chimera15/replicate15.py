"""Repeat long histories with fresh seeds and matched context controls."""

from sequence15 import run

if __name__ == "__main__":
    grid = [(length, attention, 1) for length in [17, 9, 5, 1] for attention in [True, False]]
    run(grid, seeds=(315, 415, 515), prefix="rep", table="replicate")

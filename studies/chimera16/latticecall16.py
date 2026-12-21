"""Review the held entropy model on first alerts at the original cutoffs."""

from latticebalance16 import dest
from prismcall16 import main

if __name__ == "__main__":
    main(
        dest,
        "entropy",
        "lattice",
        "These forecasts combine both players’ estimates for each possible encounter. "
        "The model allows several fights at once. Scores come from development replays.",
    )

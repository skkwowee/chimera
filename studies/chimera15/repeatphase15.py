"""Repeat the leading clock shift and two activity normalizers on matched fresh seeds."""

from dense15 import Views
from factorstate15 import Factored, check
from fineplayer15 import objective
from repeatscene15 import SEEDS
from scene15 import main

if __name__ == "__main__":
    check()
    main("repeatfactorstate", ("mean", "halfway"), SEEDS, extra=objective, factory=Factored, save_players=True)
    main("repeatdense", ("shifted",), SEEDS, extra=objective, training_views=Views(), save_players=True)

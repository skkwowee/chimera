"""Repeat the timing study using the second matched seed block."""

from repeatscene15 import SEEDS
from timing15 import MODES, Timing, main, setup

if __name__ == "__main__":
    main("repeattiming", MODES, SEEDS, extra=setup(), factory=Timing, save_players=True)

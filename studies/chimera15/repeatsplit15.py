"""Repeat the full split-time comparison with the second matched seed block."""

from repeatscene15 import SEEDS
from splittime15 import MODES, Timing, main, setup

if __name__ == "__main__":
    main("repeatsplit", MODES, SEEDS, extra=setup(), factory=Timing, save_players=True)

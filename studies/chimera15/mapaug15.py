"""Measure coordinate augmentation under simultaneous team and map exclusion."""

from functools import partial

from augment15 import Augmented, check
from transfer15 import main

if __name__ == "__main__":
    check()
    modes = ("mirror", "drop", "rigid", "translate")
    main(
        {mode: (17, True) for mode in modes},
        prefix="mapaug",
        factories={mode: partial(Augmented, mode=mode) for mode in modes},
    )

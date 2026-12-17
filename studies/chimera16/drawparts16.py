"""Remove one feature family at a time from the draw state control."""

import numpy as np
from draw16 import builder
from firstrike16 import main


def parts(h):
    valid, recipes = builder(h)
    x = recipes["state"]
    assert x.shape[-1] == 30
    return valid, {
        name: np.delete(x, slice(start, end), axis=2)
        for name, start, end in (
            ("no_social", 16, 20),
            ("no_contact", 20, 22),
            ("no_speed", 22, 24),
            ("no_turn", 24, 30),
        )
    }


if __name__ == "__main__":
    main(parts, "drawparts")

"""Distinguish teammate assignment from the spread of player resources and spacing."""

import numpy as np
from gapvalue15 import combine, main


def fields(base, z, p):
    assert z.shape[1:] == (2, 5, 13)
    spread = z.std(2)

    def dispersion(s):
        return np.column_stack([base, s[:, 0], s[:, 1], s[:, 0] - s[:, 1]])

    # Each shift preserves the full forecast distribution within each team.
    rotated = {f"shift{i}": combine(base, z, np.roll(p, i, axis=2)) for i in range(1, 5)}
    return dict(
        base=base,
        **rotated,
        resources=combine(base, z[:, :, :, :4], p),
        position=combine(base, z[:, :, :, 4:8], p),
        motion=combine(base, z[:, :, :, 8:], p),
        spread=dispersion(spread),
        resource_spread=dispersion(spread[:, :, :4]),
        position_spread=dispersion(spread[:, :, 4:8]),
        motion_spread=dispersion(spread[:, :, 8:]),
        forecast=combine(base, z, p),
    )


if __name__ == "__main__":
    main(fields, "gapcontrols")

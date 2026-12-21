"""Offline spectator exercise comparing a direct count model to baymix.

The two-team forecast counts only players recorded at the endpoint.
No withheld position belongs in advice to a participant.
"""

import numpy as np
from baydirect16 import path as direct
from baymix16 import path
from commitjoint16 import data
from history16 import development
from tidecall16 import review
from tidezone16 import labels


def main():
    d = development()[0]
    g, t = data()
    r = t["r"]
    with np.load(path("strict")) as z:
        np.testing.assert_array_equal(r, z["r"])
        b, y, prob = z["learn"], z["y"], z["player"]
    with np.load(direct("strict")) as z:
        np.testing.assert_array_equal(r, z["r"])
        a = z["full"]
    area, now, _ = labels(g, t)
    np.testing.assert_array_equal(area.reshape(-1, 2, 5).sum(2) @ [6, 1], y)
    review(d, g, t, a, b, y, now.reshape(-1, 2, 5).sum(2), prob, "bay")


if __name__ == "__main__":
    main()

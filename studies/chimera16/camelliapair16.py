"""Camellia. Do the two sides of a prospective duel agree?

At impact the first HP exchange of i need not be the first of j.
Test a shared instantaneous tendency for i to hit j within each bin
before accounting for competing opponents of each. Mirror averages
the two raw logits representing the same directed shot. Normalize
separately for each player, accounting for their own earlier hazards.
Role also shares conditional fates after reversing the winning player.
Reverse only takes the opposite view. Symmetric forecasts are a model
restriction. Flat changes only the main clock and fate law vs Chain.
All tests use development data.
"""

import numpy as np
from camellianet16 import OUT, Contact, run, tensor

MAIN = ("flat", "mirror")
TEST = ("role", "reverse")


def path(s, key):
    return OUT / f"camelliapair-{s}-{key}-local.npz"


class Paired(Contact):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.back = tensor(np.array([1, 0, 3, 2, 4, 5]))

    def adjust(self, pace, fate):
        if self.key == "flat":
            return pace, fate
        n, m = pace.shape[:2]

        def rival(a):
            q = a.transpose(3, 5).reshape(n, m, 50, 2, 4, -1)
            return q.index_select(2, self.reverse).flip(3).reshape(n, m, 10, 5, 2, 4, -1).transpose(3, 5)

        other = rival(pace[..., None]).squeeze(-1)
        if self.key == "reverse":
            return other, fate
        if self.key == "role":
            fate = 0.5 * (fate + rival(fate).index_select(-1, self.back))
        return 0.5 * (pace + other), fate


if __name__ == "__main__":
    run(MAIN, TEST, Paired, path)

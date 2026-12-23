"""Independent dense generator test for the tagged second transition on two versus two."""

import itertools

import numpy as np
from crocoiteeuclaseopalinechain16 import compile_model, propagate
from crocoiteeuclaseopalineorder16 import integrate
from scipy.linalg import expm


def reference(rate, boost, first, second, later, slots):
    rosters = [frozenset(a) for n in (2, 3, 4) for a in itertools.combinations(slots, n)]
    # Explicitly retain the first victim and shooter. Other states use dead sets.
    states = [frozenset()] + [(i, j) for i in slots for j in slots if i // 5 != j // 5] + rosters
    p = np.eye(len(states))[0]
    for h in range(4):
        matrix = np.zeros((len(p), len(p)))
        for row, state in enumerate(states):
            marked = isinstance(state, tuple)
            dead = {state[0]} if marked else set(state)
            for i in set(slots) - dead:
                for j in set(slots) - dead:
                    if i // 5 == j // 5:
                        continue
                    nxt = (i, j) if not dead else frozenset(dead | {i})
                    value = rate[i, j % 5, h] * (first if not dead else second if marked else later)
                    if marked and i == state[1]:
                        value *= boost[state[0], state[1] % 5]
                    matrix[row, states.index(nxt)] += value
            matrix[row, row] = -matrix[row].sum()
        p = p @ expm(matrix)
    victim = np.zeros(10)
    counts = np.zeros(36)
    for state, prob in zip(states, p, strict=True):
        dead = {state[0]} if isinstance(state, tuple) else set(state)
        for i in dead:
            victim[i] += prob
        counts[sum(6 if i < 5 else 1 for i in dead)] += prob
    return victim, counts


def main():
    rng = np.random.default_rng(517)
    call = compile_model()
    for slots in ((0, 1, 5, 6), (1, 4, 6, 9)):
        live = np.isin(np.arange(10), slots)
        j = 5 * (1 - np.arange(10)[:, None] // 5) + np.arange(5)
        mask = live[:, None] & live[j]
        b = dict(alive=live[None], mask=mask[None])
        for scale in (0, 0.025, 0.5):
            x = rng.random((10, 5, 4)) * mask[..., None] * scale
            gain = rng.uniform(0.3, 2.3, (10, 5))
            first, second, later = 0.85, 1.2, 0.75
            p, c = propagate(call, b, x[None], gain, first, second, later)
            a, d = reference(x, gain, first, second, later, slots)
            np.testing.assert_allclose(c[0], d, atol=1e-10, rtol=0)
            np.testing.assert_allclose(p[0], a, atol=1e-10, rtol=0)
            v = integrate(x[None], first, second, gain)
            np.testing.assert_allclose(c[0, [0, 6, 1]], v[0, -1, :3], atol=1e-10, rtol=0)
    print("six dense reference checks passed")


if __name__ == "__main__":
    main()

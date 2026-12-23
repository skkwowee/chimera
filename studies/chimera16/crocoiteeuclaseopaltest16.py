"""Check the complete mask distribution and event tags by explicit recursion."""

import numpy as np
from crocoiteeuclaseopallaw16 import BITS, compile_process, solve


def enumerate_paths(roster, x):
    out = np.zeros(1026)

    def visit(state, weight, depth, first):
        stop = np.exp(x[50] * min(depth, 3))
        links = [(u, v, x[5 * u + v % 5]) for u in state for v in state if u // 5 != v // 5]
        p = weight / (stop + sum(rate for _, _, rate in links))
        out[roster ^ sum(1 << k for k in state)] += p * stop
        for u, v, rate in links:
            if depth == 1:
                out[1024] += p * rate * (first == u)
                out[1025] += p * rate * (first == v)
            visit(state - {u}, p * rate, depth + 1, v)

    visit(set(np.flatnonzero(BITS[roster]).tolist()), 1.0, 0, None)
    return out


def main():
    rng = np.random.default_rng(7741)
    ids = np.array([33, 35, 99, 103, 231, 227, 97, 39] * 3)
    w = rng.exponential(0.25, (len(ids), 51))
    w[:, 50] = np.repeat([-0.7, 0.0, 0.7], 8)
    got = solve(compile_process(), BITS[ids].astype(bool), w)
    expected = np.stack([enumerate_paths(int(r), x) for r, x in zip(ids, w, strict=True)])
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
    print("24 exhaustive comparisons passed")


if __name__ == "__main__":
    main()

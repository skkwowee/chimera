"""Cross-check analytic marginalization against independent numerical quadrature."""

import numpy as np
from crocoiteeuclasesphenelaw16 import graph, inputs, links, solve


def main():
    b = inputs()
    _, _, _, _, normal, reply, again = graph(b)
    rng = np.random.default_rng(887)
    n = 7
    a = rng.uniform(0.0001, 0.04, (n, 50, 4))
    a[0] = 0
    a[1, 1:] = 0
    a[2, :, 2] = 0
    m = rng.normal(size=(n, 50, 5, 6))
    w = rng.normal(size=(n, 12, 4)) * 0.2
    ii, j, h, rr, ss = links()
    pts, weights = np.polynomial.legendre.leggauss(18)
    for carry in (False, True):
        result = solve(a, w, m, normal.astype(float), carry)
        for row in range(n):
            for link in (0, 4, 17, 36, 49):
                rate = a[row].copy()
                for idx, col in [(rr, 0), (ss, 6)]:
                    rate[idx[link]] *= np.exp((m[row, link] @ w[row, col : col + 6]).clip(-3, 3))
                rate[~(normal | reply | again)[link]] = 0
                for horizon in (2, 4):
                    out = np.zeros(50)
                    for k in range(horizon):
                        for z, weight in zip(pts, weights, strict=True):
                            t = k + (1 + z) / 2
                            prob = (
                                np.exp(-(a[row] * np.clip(t - np.arange(4), 0, 1)).sum()) * a[row, link, k] * weight / 2
                            )
                            start = t if carry else 0
                            length = np.clip(start + horizon - t - np.arange(4), 0, 1) - np.clip(
                                start - np.arange(4), 0, 1
                            )
                            for d, v in enumerate(length):
                                total = rate[:, d].sum()
                                if total:
                                    q = -np.expm1(-v * total)
                                    out += prob * q * rate[:, d] / total
                                    prob *= 1 - q
                    expected = [out[reply[link]].sum(), out[again[link]].sum()]
                    if horizon == 4:
                        expected.extend([out[:25].sum(), out[25:].sum()])
                    actual = result[row, link, 5:] if horizon == 2 else result[row, link, 1:5]
                    np.testing.assert_allclose(expected, actual, atol=2e-8, rtol=1e-6)
    print("Verified quadrature, empty processes, single link and missing bins")


if __name__ == "__main__":
    main()

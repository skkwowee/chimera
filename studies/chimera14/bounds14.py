"""Development sensitivity of the lower bootstrap bound to the choice of six series."""

from itertools import combinations, combinations_with_replacement, product
from math import factorial, prod

import numpy as np
import pandas as pd
from features14 import OUT
from report14 import report
from search14 import TASKS
from six14 import load_forecasts


def main():
    d, y, pred = load_forecasts()
    series = report(d, y, **pred)["series"].pivot(index="series", columns="task", values="gain")
    subsets = np.array(list(combinations(range(len(series)), 6)))
    draws = np.array(list(combinations_with_replacement(range(6), 6)))
    counts = np.array([np.bincount(draw, minlength=6) for draw in draws])
    multiplicity = np.array([factorial(6) // prod(map(factorial, row)) for row in counts])
    assert len(subsets) == 8008 and len(counts) == 462 and multiplicity.sum() == 6**6
    # The usual linearly interpolated 2.5th percentile spans two ordered draws.
    pos = 0.025 * (6**6 - 1)
    ranks = np.array([int(pos), int(pos) + 1])
    results = []
    for task in TASKS:
        samples = series[task].to_numpy()[subsets]
        lower = []
        for block in np.array_split(samples, 32):
            means = block @ counts.T / 6
            order = means.argsort(axis=1)
            cumulative = multiplicity[order].cumsum(axis=1)
            edges = [order[np.arange(len(block)), (cumulative > r).argmax(axis=1)] for r in ranks]
            a, b = [means[np.arange(len(block)), edge] for edge in edges]
            lower.extend(a + (pos - int(pos)) * (b - a))
        lower = np.asarray(lower)
        for i in [0, lower.argmin(), np.abs(lower).argmin()]:
            direct = samples[i][np.array(list(product(range(6), repeat=6)))].mean(1)
            np.testing.assert_allclose(lower[i], np.quantile(direct, 0.025), atol=1e-14)
        results.append(
            dict(
                task=task,
                subsets=len(lower),
                positive_lower=int((lower > 0).sum()),
                minimum=lower.min(),
                median=np.median(lower),
                maximum=lower.max(),
            )
        )
    table = pd.DataFrame(results)
    table.to_csv(OUT / "bounds.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

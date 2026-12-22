"""Magnolia. Which probability changed the trade forecast?

Exploratory comparison of Bound with Jasmine Credit. Replace four
held forecast components in every possible order and average the
incremental reduction in summed Brier. This describes which predicted
probabilities account for a score change. It cannot allocate causal
credit to players. No training or changes to either underlying model.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from jasminenet16 import shooter
from magnoliascore16 import OUT, SPLITS, bootstrap, credit, development, load, panels, read, score


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def pieces(z, i, p):
    h = z["i"][i]
    b = np.arange(len(i))
    src = p["cause"][b, h].reshape(-1, 2, 5)
    safe = p["safe"][b, h].reshape(-1, 2, 5)
    when = src.sum(2, keepdims=True)
    yes = when.sum(1, keepdims=True)
    return yes, ratio(when, yes), ratio(src, when), ratio(safe, src).clip(0, 1)


def main():
    z, _ = load()
    d = development()[0]
    tag = shooter(z)
    rows = []
    for s in SPLITS:
        i, new = read(z, s, "bound")
        old = credit(z, s, i)
        h = z["i"][i]
        k = tag[i, h]
        alive = z["lost"][i, (1 - h // 5) * 5 + k % 5] > 128
        y = np.where(alive, k, 10)
        parts = [pieces(z, i, p) for p in (old, new)]
        for task in ("safe", "late"):
            scores = []
            for mask in range(16):
                q = 1.0
                for j in range(4):
                    q = q * parts[(mask >> j) & 1][j]
                if mask in (0, 15):
                    expected = (new if mask else old)["safe"][np.arange(len(i)), h]
                    np.testing.assert_allclose(q.reshape(-1, 10), expected, atol=3.0e-7)
                scores.append(score(q, y) if task == "safe" else score(q[:, 1, :], np.where(y >= 5, y - 5, 5)))
            change = np.zeros((4, len(i)))
            for path in permutations(range(4)):
                mask = 0
                for j in path:
                    m = mask | (1 << j)
                    change[j] += (scores[mask] - scores[m]) / 24
                    mask = m
            np.testing.assert_allclose(change.sum(0), scores[0] - scores[15], atol=1.0e-12)
            for scope, b in panels(z, i).items():
                stat = bootstrap(d, z["r"][i[b]])
                for name, delta in zip(("trade", "time", "name", "survival"), change, strict=True):
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            part=name,
                            n=len(b),
                            base=scores[0][b].mean(),
                            score=scores[15][b].mean(),
                            **stat(delta[b]),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "magnoliaparts.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and scope=="all"').to_string(index=False))


if __name__ == "__main__":
    main()

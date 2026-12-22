"""Peony. Does the identity of the opening killer matter for lead loss?

Hold the complete engagement and casualty forecasts, original
observation features and training labels fixed. Change just the
partition of held expected outcomes into shooter, allies, players
meeting the shooter and other opponents. Evaluate the same combined
count and role model as peonyhold16. All five initial teammates are
alive at 5v4. Average clipped forecasts over four wrong focal players
and over all five potential focal players. Single rotates by one.
This tests role assignment in the correction only. Development only.
"""

import numpy as np
import pandas as pd
from peonyhold16 import OUT, advantage, bootstrap, development, first, observed, paths, predictors, read, truth


def main():
    z = read()
    control = predictors(z)[1]
    loss = observed(z)[1]
    actual, margin = truth(z)
    lost, _, _ = paths(z, margin["bridge"])
    d = development()[0]
    rows = []
    for s in ("strict", "teams", "maps", "extra"):
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            ix = f["idx"]
        head = first(z["r"][ix], z["tick"][ix], -ix)
        g = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        u = ix[g]
        stat = bootstrap(d, z["r"][u])
        h = z["i"][u]
        fail = lost <= 512
        forecasts = []
        for shift in range(5):
            hero = z["i"].copy()
            hero[u] = 5 * (h // 5) + (h + shift) % 5
            assert (z["x"][u, 1, hero[u], 5] > 0).all()
            out, _ = advantage({**z, "i": hero}, actual, control, s, ix, loss, dict(bridge=-fail.astype(int)))
            if shift == 0:
                pooled = out["team"][g]
                count = out["count"][g]
            np.testing.assert_allclose(out["team"][g], pooled, atol=2.0e-6)
            np.testing.assert_array_equal(out["count"][g], count)
            forecasts.append(1 - out["both"][g])
        q = np.stack(forecasts)
        a = (q[0] - fail[u]) ** 2
        if s == "strict":
            np.testing.assert_allclose(a.mean(), 0.2010437498, atol=1.0e-8)
        for name, p in dict(single=q[1], others=q[1:].mean(0), all=q.mean(0)).items():
            b = (p - fail[u]) ** 2
            rows.append(
                dict(
                    split=s,
                    ref=name,
                    n=len(g),
                    base=b.mean(),
                    score=a.mean(),
                    change=abs(p - q[0]).mean(),
                    **stat(b - a),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "peonyroles.csv", index=False, float_format="%.10f")
    print(table.query("ref=='others'").to_string(index=False))


if __name__ == "__main__":
    main()

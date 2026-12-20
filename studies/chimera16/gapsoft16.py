"""Is the conditional shooter log loss gain a confidence change?
Fixed temperature sweep on development only, no parameter selection for use.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    rows = []
    d = load_forecasts()[0]
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        r = z["r"]
        shot = np.load(OUT / "nextfire-local.npy")[r]
        shot = np.where(shot > 0, shot, 193)
        use = (shot == shot.min(1, keepdims=True)).sum(1) == 1
        assert use.sum() == 358
        y = shot[use].argmin(1)
        g = pd.factorize(d.series.iloc[r[use]])[0]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for name in ("pair", "later", "mixed", "shooter"):
            p = z[name][use].sum(2)
            np.testing.assert_allclose(p.sum(1), 1)
            for t in (1, 1.25, 1.5, 1.75, 2):
                q = p ** (1 / t)
                q /= q.sum(1, keepdims=True)
                loss = -np.log(q[np.arange(len(y)), y])
                if name == "pair" and t == 1:
                    ref = loss
                boot = w @ np.bincount(g, ref - loss) / (w @ np.bincount(g))
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        temperature=t,
                        n=len(y),
                        confidence=q.max(1).mean(),
                        accuracy=(q.argmax(1) == y).mean(),
                        nll=loss.mean(),
                        gain=(ref - loss).mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapsoft.csv", index=False)
    print(df.query("model=='pair' or (model=='later' and temperature==1)").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

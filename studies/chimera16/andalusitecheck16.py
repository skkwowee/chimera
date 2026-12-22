"""Andalusite. Did enforcing the return constraint help?

Score returned kills, casualty counts and win given counts. Compare
joint training with the unconstrained model and post hoc truncation
at the available killer loss mass. Truncation changes only trade
scores. Keep all three ages separate and all windows in scope.
Series intervals hold development forecasts fixed. Spectator only.
"""

import numpy as np
import pandas as pd
from andalusitelink16 import path
from andalusiteprice16 import common, prices, subset, transfer
from andalusitescore16 import OUT, SPLITS, bootstrap, development, evaluate, get, gold, load, marginal


def main():
    z = transfer(load())
    y = gold(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        raw = get(z, s, "fresh")
        base = evaluate(z, raw)
        t = raw["triple"]
        limit = raw["loss"]
        clipped = t * np.minimum(1, limit / t.sum(3).clip(1.0e-12))[:, :, :, None]
        assert (clipped.sum(3) <= limit + 1.0e-6).all()
        base["clipped"] = marginal(clipped)
        for key in ("linked", "soft") if s == "strict" else ("linked",):
            with np.load(path(s, key)) as f:
                for c in ("age", "tick", "v", "r"):
                    np.testing.assert_array_equal(z[c], f[c])
                o = {c: f[c].astype(float) for c in raw}
            assert (o["triple"].sum(3) <= o["loss"] + 1.0e-6).all()
            obj = evaluate(z, o)
            obj["clipped"] = obj["trader"]
            for age in (0, 16, 32):
                m = z["age"] == age
                a = subset(z, m)
                _, roll = prices(a, s, common(a))
                stat = bootstrap(d, z["r"][m])
                for task in ("trader", "clipped", "live_return", "triple", "any", "loss", "counts", "swing", "win"):
                    if task == "win":
                        p, q = (roll(v["counts"][m]) for v in (obj, base))
                        truth = a["win"]
                    else:
                        p, q = (v[task][m] for v in (obj, base))
                        truth = y[task if task != "clipped" else "trader"][m]
                    new, old = [((f - truth) ** 2).reshape(len(f), -1).sum(1) for f in (p, q)]
                    rows.append(
                        dict(
                            split=s,
                            model=key,
                            age=age,
                            task=task,
                            n=len(p),
                            score=new.mean(),
                            base=old.mean(),
                            excess=(t[m].sum(3) - limit[m]).clip(0).sum((1, 2)).mean(),
                            **stat(old - new),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "andalusitecheck.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and model=='linked' and task=='trader'").to_string(index=False))


if __name__ == "__main__":
    main()

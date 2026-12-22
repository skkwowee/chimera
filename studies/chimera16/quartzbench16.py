"""Quartz. Match the 5v4 clocks with Peony's numerical controls.

Compare probabilities implied by the 241-class law with dedicated
models of continuous lead loss and ending behind or tied. Integrate
over both names and both time windows. No threshold exclusions.
The blend is an exploratory equal mixture of two forecasts. Also
compare exchange timing against Peony's delayed model. All panels
development only. Series intervals do not cover model selection.
"""

import numpy as np
import pandas as pd
from peonyhold16 import advantage, observed, paths, predictors, read, truth
from quartzscore16 import OUT, SPLITS, bootstrap, development, labels, load, panels, parts, targets, values
from quartzscore16 import read as forecast


def main():
    z = read()
    control = predictors(z)[1]
    loss = observed(z)[1]
    actual, margin = truth(z)
    lost, _, _ = paths(z, margin["bridge"])
    state, _ = load()
    t = targets(state)
    np.testing.assert_array_equal(z["kills"], state["kills"])
    d = development()[0]
    rows = []
    for s in SPLITS:
        results = {}
        for k in ("relay", "direct", "solo", "still", "quiet", "teamcue"):
            if s != "strict" and k in ("still", "quiet", "teamcue"):
                continue
            i, q, _ = forecast(state, s, k)
            _, p, y = parts(state, t, i, q)
            results[k] = values(p)
        g = panels(state, i)["opening"]
        idx = i[g]
        stat = bootstrap(d, z["r"][idx])
        np.testing.assert_array_equal(y["lag"][g], lost[idx])
        for name, fail in dict(drop=lost <= 512, late=(lost > 128) & (lost <= 512), down=margin["bridge"] < 0).items():
            model, _ = advantage(z, actual, control, s, i, loss, dict(bridge=-fail.astype(int)))
            event = fail[idx]
            np.testing.assert_array_equal(event, labels(y)[name][g])
            bank = {k: x[name][g] for k, x in results.items()}
            bank["peony"] = 1 - model["both"][g]
            bank["count"] = 1 - model["count"][g]
            bank["mix"] = 0.5 * (bank["direct"] + bank["peony"])
            assert all(np.isfinite(v).all() for v in bank.values())
            for ref in ("peony", "count", "direct"):
                for key, v in bank.items():
                    if key == ref or key == "count" or (ref != "direct" and key in ("still", "quiet", "teamcue")):
                        continue
                    x = bank[ref]
                    a = (x - event) ** 2
                    b = (v - event) ** 2
                    rows.append(
                        dict(
                            split=s,
                            task=name,
                            ref=ref,
                            model=key,
                            n=len(g),
                            hits=event.sum(),
                            rate=event.mean(),
                            expected=v.mean(),
                            ref_mean=x.mean(),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quartzbench.csv", index=False, float_format="%.10f")
    print(table.query("ref=='peony' and model=='direct' and task=='drop'").to_string(index=False))


if __name__ == "__main__":
    main()

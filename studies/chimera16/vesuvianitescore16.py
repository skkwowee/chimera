"""Vesuvianite. Test if projected movement identifies the trader.

Primary is summed Brier of trader identity or none for Fresh versus
Here. The triple includes victim, killer and responder. All players
and all pauses at risk remain in the denominator. Only the separate
ranking diagnostic conditions on any actual trade. Spectator only.
"""

import numpy as np
import pandas as pd
from scapolitescore16 import (
    OUT,
    bootstrap,
    common,
    comparison,
    complete,
    counts,
    data,
    development,
    forecast,
    joint,
    labels,
    marginal,
    outcomes,
    pathway,
    prices,
)
from scapolitescore16 import path as previous
from scapolitescore16 import read as earlier
from vesuvianitenet16 import MAIN, SPLITS, TEST, path, read


def main():
    z = data()
    t = outcomes(z)
    live = z["ten_live"]
    states = counts(live, z["ten_y"][:, :, 2].astype(float), z["side"])
    y = labels(z)
    y.update(trader=marginal(t), triple=complete(t), counts=states, win=z["win"], any=t.sum((1, 2, 3)))
    d = development()[0]
    active = y["any"] > 0
    stat = bootstrap(d, z["r"])
    sub = bootstrap(d, z["r"][active])
    rows = []
    for s in SPLITS:
        direct, rate = prices(z, s, common(z))
        models = {"direct": dict(win=direct)}
        old = comparison(z, s)
        for k in MAIN + ("multi",) + (TEST if s == "strict" else ()):
            p = earlier(z, previous(s, "coupled")) if k == "multi" else read(z, path(s, k))
            obj = pathway(p[:, :, :412])
            obj["counts"] = joint(z, p)[0]
            obj["win"] = rate(obj["counts"])
            models[k] = obj
            tr = forecast(p)
            np.testing.assert_allclose(marginal(tr)[:, :10], p[:, :, 412:422].mean(0), atol=1e-6)
            assert not marginal(tr)[:, :10][~live].any()
            old[k] = tr
        for k, tr in old.items():
            models.setdefault(k, {}).update(trader=marginal(tr), triple=complete(tr), any=tr.sum((1, 2, 3)))
        for key in ("fresh", "walk"):
            for k, ref in models.items():
                if key == k or (key == "walk" and k not in ("here", "multi")):
                    continue
                for task, v in ref.items():
                    a = models[key][task]
                    err = (a - y[task]) ** 2
                    ctrl = (v - y[task]) ** 2
                    if err.ndim == 2:
                        err, ctrl = err.sum(1), ctrl.sum(1)
                    rows.append(
                        dict(
                            split=s,
                            model=key,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=err.mean(),
                            base=ctrl.mean(),
                            **stat(ctrl - err),
                        )
                    )
                    if task == "trader":
                        hit = [(w[active, :10].argmax(1) == y[task][active].argmax(1)).astype(float) for w in (a, v)]
                        rows.append(
                            dict(
                                split=s,
                                model=key,
                                ref=k,
                                task="accuracy",
                                n=active.sum(),
                                score=hit[0].mean(),
                                base=hit[1].mean(),
                                **sub(hit[0] - hit[1]),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vesuvianitescore.csv", index=False, float_format="%.10f")
    print(df.query("model=='fresh' and ref=='here' and task=='trader'").to_string(index=False))


if __name__ == "__main__":
    main()

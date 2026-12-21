"""Average T win probabilities over all possible reciprocal first-hit counts.

Fit one response for the held state and the observed number of T and CT
first hits on disjoint pairs in *training* only. Compare a matched direct
fit and the earlier opening kill model. Never supply realized damage or
opponent assignments on test clocks. Aggregate by series and round.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from focalprice16 import forecast, readout
from history16 import OUT, development, load_forecasts
from leanforce16 import models
from order16 import weights
from pressmatch16 import compare
from prismbalance16 import C, T, observed, path
from prismfit16 import SPLITS
from prismmatch16 import truth
from reticleevent16 import data
from scipy.special import expit
from strandgrid16 import grid
from volleyfirst16 import folds


def main(source=path, model="joint", reference="even", name="prismpay"):
    d, h = development()[:2]
    t = data()
    r = t["r"]
    pre, raw, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    wins = d.win.to_numpy()[r]
    a, b, _ = observed(truth(t)[0], t["hurt"])
    fields = np.stack([T, C, T * C, T >= 1, C >= 1, T - C, (T > C) * 2, (T < C) * 2], 2)
    train = np.c_[x, fields[a, b]]
    rows = []
    g = grid()
    for split in SPLITS:
        use, groups = folds(d, r, len(load_forecasts()[0]), split)
        with np.load(source(split)) as f:
            np.testing.assert_array_equal(r[use], f["r"])
            law = f[model]
            neutral = f[reference]
        z = readout(split)
        np.testing.assert_array_equal(r[use], z["r"])
        out = dict(wide=z["wide"], pressure=forecast(z["pressure"], z["values"]))
        out.update({k: np.zeros(use.sum()) for k in ["direct", "joint", reference, "reverse"]})
        for tr, te in groups:
            j = te[use]
            m = fitlog(x[tr], wins[tr])
            out["direct"][j] = m.predict_proba(x[te])[:, 1]
            m = fitlog(train[tr], wins[tr])
            beta = m.coef_[0]
            logit = x[te] @ beta[: x.shape[1]] + m.intercept_[0]
            price = expit(logit[:, None, None] + fields @ beta[x.shape[1] :])
            for k, p in [("joint", law), (reference, neutral), ("reverse", law.transpose(0, 2, 1))]:
                out[k][j] = (price * p[j]).sum((1, 2))
        with np.load(OUT / f"strandvalue-{split}-local.npz") as f:
            np.testing.assert_allclose(out["direct"], f["direct"][r[use]], atol=1e-7)
        out["blend"] = out["pressure"] + 0.5 * (out["joint"] - out["direct"])
        out["blend"] = out["blend"].clip(0, 1)
        np.savez(OUT / f"{name}-{split}-local.npz", r=r[use], **out)
        for scope, mask in dict(all=use[use], ray=~g["hidden"][r[use]], hidden=g["hidden"][r[use]]).items():
            frame = d.iloc[r[use][mask]]
            w = weights(frame)
            for ref, key in [(v, "joint") for v in ["direct", "pressure", reference, "reverse", "wide"]] + [
                ("pressure", "blend")
            ]:
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=ref,
                        model=key,
                        **compare(frame, wins[use][mask], out[ref][mask], out[key][mask], w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(
        df.query("split=='strict' and scope!='hidden'")[
            ["scope", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

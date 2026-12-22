"""Hematite. Separate response incidence from helper identity.

Exploratory fixed recombinations after inspecting strict results.
Use only held predictions. A responding teammate must have no
recent fire. Score both total and individual probability. No refit.
Apply the same first alert threshold to each recombination.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from hematitescore16 import OUT, SPLITS, bootstrap, development, load, loss, read, tasks, truth


def main():
    z = load()
    y = truth(z)["fresh"]
    stat = bootstrap(development()[0], z["r"])
    groups = z["r"] * 2 + z["side"]
    quiet = z["live"] & (z["flags"][:, :, 1] == 0)
    rows = []
    for s in SPLITS:
        f = {k: tasks(z, read(z, s, k))["fresh"] for k in ("cover", "target", "deaf", "baseline")}

        def total(t):
            return t.sum(1, keepdims=True)

        def share(t):
            return t / total(t).clip(min=1.0e-10)

        a, b = f["cover"], f["deaf"]
        f["mix"] = (a + b) / 2
        f["rate"] = total(b) * share(a)
        f["names"] = total(a) * share(b)
        f["uniform"] = total(b) * share(quiet)
        f["soft"] = total(b) * share(np.sqrt(a * b))
        for k, p in f.items():
            assert np.isfinite(p).all() and not p[~quiet].any()
            choice = p.argmax(1)
            prob = p.max(1)
            ix = first(groups, z["tick"], prob, prob >= 0.1)
            hit = ix[y[ix, choice[ix]] > 0]
            for ref in ("cover", "deaf"):
                if k == ref:
                    continue
                base = loss(y, f[ref])
                model = loss(y, p)
                rows.append(
                    dict(
                        split=s,
                        ref=ref,
                        model=k,
                        n=len(y),
                        eligible=len(np.unique(groups)),
                        base=base.mean(),
                        score=model.mean(),
                        **stat(base - model),
                        team=loss(total(y)[:, 0], total(p)[:, 0]).mean(),
                        calls=len(ix),
                        hits=len(hit),
                        observed=len(hit) / len(ix),
                        predicted=prob[ix].mean(),
                        median=np.median(z["shot"][hit]) / 64,
                        seconds=(z["shot"][hit] >= 64).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hematiteseparate.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref=='deaf'").to_string(index=False))


if __name__ == "__main__":
    main()

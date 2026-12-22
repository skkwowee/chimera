"""Petedunnite. Conditional diagnostics after a hypothetical kill.

Score the forecast made at the earlier pause given the identity of
the next victim and finisher for each observed death. Fresh is an
opposing gun wound survived through its tick within 250 ms after
the kill. Both requires a fresh wound and subsequent finisher death
within 96 ticks of the kill. Again means a second kill in 250 ms.
Harm is pre-kill teammate damage. Development only.
"""

import numpy as np
import pandas as pd
from esseneitescore16 import OUT, actual, assess_one, development, models, previous, read, terms
from petedunnitesignal16 import FILE, states


def decode(v):
    p = terms(v)
    if v.shape[1] > 13:
        j = v[:, 13:].reshape(-1, 2, 8)
        fresh = np.array([2, 3, 6, 7])
        return dict(
            reply=p["reply"],
            name=p["name"],
            joint=p["joint"],
            fresh=j[:, :, fresh].sum((1, 2)),
            both=j[:, 1, fresh].sum(1),
            again=j[:, :, 4:].sum((1, 2)),
            harm=j[:, :, 1::2].sum((1, 2)),
        )
    return dict(reply=p["reply"], name=p["name"])


def main():
    z = read()
    use, d, a, b, _, _ = states(z)
    m = z["dt"] == 16
    death = d[m] & use[m, None, None]
    i, j, k = np.where(death)
    fr = development()[0].iloc[z["r"][m][i]].reset_index(drop=True)
    with np.load(FILE) as f:
        ix = f["row"], f["victim"], f["foe"]
    h = death[ix]
    for v, w in zip(ix, (i, j, k), strict=True):
        np.testing.assert_array_equal(v[h], w)
    target = decode(actual(a[m][death], b[m][death]))
    rows = []
    print(len(i), {k: t.sum() for k, t in target.items() if t.ndim == 1})
    for s in ("strict", "teams", "maps"):
        v = {k_: u[h] for k_, u in models(FILE, z, m, s).items()}
        v.update(previous(z, m, s, (i, j, k)))
        pred = {k_: decode(t) for k_, t in v.items()}
        for task, y in target.items():
            p = {k_: t[task] for k_, t in pred.items() if task in t}
            assess_one(rows, dict(r=z["r"][m][i]), fr, s, np.ones(len(i), bool), "all", task, y, p, "chain")
    pd.DataFrame(rows).to_csv(OUT / "petedunnitepath.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

"""Ilmenite. First qualifying forecast per round and side at +16.

Lead measures time to the named responder's first subsequent gun
discharge capped by damage. Fresh requires silence for the prior
half second and a recorded shot at least half a second out by hit.
Overlapping lists. No condition on a future event to issue an alert.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from hematitescore16 import OUT, load, tasks, truth


def lists(model="owner"):
    z = load()
    i = np.flatnonzero(z["age"] == 16)
    with np.load(OUT / "ilmeniterate-strict-local.npz") as f:
        for field in ("r", "tick", "v"):
            np.testing.assert_array_equal(z[field], f[field])
        p = tasks(z, f[model])
        q = tasks(z, f["deaf"])
    y = truth(z)
    for k, cut in [
        ("fresh", 0.10),
        ("second", 0.055),
        ("secure", 0.08),
        ("convert", 0.06),
        ("avenge", 0.03),
        ("reply", 0.3),
    ]:
        name = p[k].argmax(1)
        prob = p[k].max(1)
        ix = i[first(z["r"][i] * 2 + z["side"][i], z["tick"][i], prob[i], prob[i] >= cut)]
        good = y[k][ix, name[ix]] > 0
        if k != "reply":
            assert not z["flags"][ix, name[ix], 1].any()
            assert z["fresh"][ix[good]].all()
        yield z, i, k, cut, p[k], q[k], name, ix, good


def main():
    rows = []
    for model in ("owner", "adjust", "split", "deaf", "direct"):
        for z, i, k, c, p, _, names, ix, good in lists(model):
            j = ix[good]
            lead = np.minimum(z["shot"][j], z["lag"][j]) / 64
            rows.append(
                dict(
                    model=model,
                    task=k,
                    cut=c,
                    eligible=len(np.unique(z["r"][i] * 2 + z["side"][i])),
                    calls=len(ix),
                    coverage=len(ix) / len(np.unique(z["r"][i] * 2 + z["side"][i])),
                    hits=good.sum(),
                    miss=(~good).sum(),
                    observed=good.mean(),
                    pred=p[ix, names[ix]].mean(),
                    lag=np.median(z["lag"][j]) / 64,
                    lead=np.median(lead),
                    half=(lead >= 0.5).sum(),
                    second=(lead >= 1).sum(),
                    fresh=z["fresh"][j].sum(),
                    won=z["win"][j].sum(),
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "ilmenitecalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

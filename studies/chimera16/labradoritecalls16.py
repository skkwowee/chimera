"""Labradorite. First qualifying forecast per round and side at +32.

Lead measures time to the named responder's first subsequent gun
discharge capped by damage. Fresh requires silence for the prior
half second and a recorded shot at least half a second out by hit.
Overlapping lists. No condition on a future event to issue an alert.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from labradoritescore16 import OUT, load, read, tasks, truth


def lists():
    z = load()
    i = np.flatnonzero(z["age"] == 32)
    p = tasks(z, read(z, "strict", "burst"))
    q = tasks(z, read(z, "strict", "deaf"))
    y = truth(z)
    for k, cut in [
        ("fresh", 0.10),
        ("active", 0.30),
        ("secure", 0.08),
        ("quiet", 0.17),
        ("avenge", 0.03),
        ("reply", 0.3),
    ]:
        name = p[k].argmax(1)
        prob = p[k].max(1)
        ix = i[first(z["r"][i] * 2 + z["side"][i], z["tick"][i], prob[i], prob[i] >= cut)]
        good = y[k][ix, name[ix]] > 0
        if k == "active":
            assert z["flags"][ix, name[ix], 1].all()
        if k in ("fresh", "secure", "avenge", "quiet"):
            assert not z["flags"][ix, name[ix], 1].any()
            if k != "quiet":
                assert z["fresh"][ix[good]].all()
        yield z, i, k, cut, p[k], q[k], name, ix, good


def main():
    rows = []
    for z, i, k, c, p, _, names, ix, good in lists():
        j = ix[good]
        lead = np.minimum(z["shot"][j], z["lag"][j]) / 64
        rows.append(
            dict(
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
    df.to_csv(OUT / "labradoritecalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

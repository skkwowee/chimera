"""Pectolite. Does the strength of the fallen player's active weapon matter?

Fit on realized casualties in training only. At prediction, integrate the
margin exactly and approximate equipment losses using their unconditional
expectation as a common logit offset. Separate inventory context alone.
Active weapons are a snapshot, not a player's full inventory.
"""

import numpy as np
import pandas as pd
from pectolitegun16 import FILE, KIT
from pectolitescore16 import development, e, estimate, g, labels, m, read, sequence


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    with np.load(KIT) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        kit = f["kit"][ix].astype(float)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    side = 1 - 2 * ally.astype(int)
    dead = labels(z)[1]
    margin = (dead * side).sum(1)
    signed = side[:, :, None] * kit * z["live"][:, :, None]
    core = np.c_[z["core"], z["margin"], -signed.sum(1)]
    actual = (signed * dead[:, :, None]).sum(1)
    y = z["win"].astype(float)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p, mass, *_ = sequence(arms[split + "_ready"], ally)
        pred = (signed * p[:, :, None]).sum(1)
        direct = net[split + "_real"]
        base = (mass * estimate(z, cv, margin)).sum(1)
        now = np.zeros(len(y))
        loss = np.zeros(len(y))
        for tr, te in zip(*cv, strict=True):
            x, st = m.transform(core, tr)
            xfit = np.c_[x, 4 * margin[tr]]
            for out, extra in [(now, False), (loss, True)]:
                b = m.logistic(np.c_[xfit, 4 * actual[tr]] if extra else xfit, y[tr], penalty=120)
                n = x.shape[1]
                h = st(core[te]) @ b[:n]
                if extra:
                    h += 4 * pred[te] @ b[n + 1 :]
                out[te] = (mass[te] * m.expit(h[:, None] + 4 * b[n] * np.arange(-5, 6))).sum(1)
        for scope, i in [("all", np.arange(len(y))), ("first", e.first_crossing(z, np.ones(len(y)), 0))]:
            for a, b, t in [
                (base, now, "context"),
                (now, loss, "loss"),
                (base, loss, "combined"),
                (direct, loss, "direct"),
            ]:

                def scores(v, y=y, direct=direct):
                    return np.c_[(v - y) ** 2, ((v + direct) / 2 - y) ** 2]

                g.summarize(rows, meta.iloc[i], "brier", split, scope, t, ["win", "blend"], scores(a)[i], scores(b)[i])
    pd.DataFrame(rows).to_csv(m.OUT / "pectolitecost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

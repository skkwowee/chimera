"""One name per round at the same first eligible clock and exact-pair audit."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitefrontfirst16 import score, units
from crocoitefrontlink16 import FILE, development, g, sample
from crocoitefrontten16 import FILE as TEN
from crocoitefrontten16 import OUT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(TEN) as a:
        s, w, p, contact, pair = [f[k] for k in ("s", "w", "p", "contact", "pair")]
        q = a["q"]
        np.testing.assert_array_equal(s, a["s"][q])
        np.testing.assert_array_equal(w, a["w"])
        hidden = (w != a["i"][q]) & (w != a["j"][q]) & ~a["view"][q, w].any(1)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(hidden=hidden))
        labels = np.c_[contact < 999, pair < 999, (pair == contact) & (pair < 999), contact < pair].astype(float)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            loss = {}
            pick = {}
            for mode in ("full", "none", "reverse"):
                prob = a[split + "_" + mode][:, 8]
                link = f[split + "_" + mode]
                loss[mode] = (link[:, [0, 2, 3, 4]] - labels) ** 2
                j = first(z, s, 32, w, prob, hidden, 0)
                np.testing.assert_array_equal(r[j], np.arange(len(ids)))
                pick[mode] = 1 - labels[j]
                for name, pred, delay in (("any", prob, contact), ("pair", link[:, 2], pair)):
                    for cut in (0, 0.2, 0.3, 0.4, 0.5, 0.6):
                        b = first(z, s, 32, w, pred, hidden, cut)
                        if not len(b):
                            continue
                        hit = b[delay[b] < 999]
                        rows.append(
                            dict(
                                panel="alert",
                                endpoint=name,
                                design=mode,
                                split=split,
                                cut=cut,
                                n=len(b),
                                hits=len(hit),
                                forecast=pred[b].mean(),
                                lead=np.median(delay[hit]) if len(hit) else np.nan,
                                linked=(pair[b] < 999).sum(),
                                linked_first=((pair[b] == contact[b]) & (pair[b] < 999)).sum(),
                                separate=(contact[b] < pair[b]).sum(),
                            )
                        )
            names = ["any", "pair", "linked_first", "separate"]
            score(rows, d, plan, split, "brier", loss, names, "full")
            score(
                rows, d, units(dict(r=ids), np.arange(len(ids)), dict(all=ids >= 0)), split, "miss", pick, names, "full"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

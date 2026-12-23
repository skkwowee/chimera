"""Forecast danger by defender, with time and assignment controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasekitepair16 import FILE, OUT, SPLITS, load
from crocoitefeedscore16 import first, units


def main():
    z, y, sight, d = load()
    ids, r = np.unique(z["r"], return_inverse=True)
    rows = []
    calls = []
    with np.load(FILE) as f:
        for split in SPLITS:
            for key in ("hurt", "death"):
                ok = ~y["tie"] if key == "hurt" else np.ones(len(r), bool)
                j = np.flatnonzero(ok)
                lag = (y["damage"].min(1) if key == "hurt" else y["kill"])[ok]
                t = z["t"][ok]
                who = (y["first"] if key == "hurt" else y["gun"] - 5)[ok]
                hit = lag <= 128
                target = hit[:, None] & (np.arange(5) == who[:, None])
                plan = units(dict(r=ids), r[ok], dict(all=j >= 0, late=t - z["drop"][ok] >= 64))
                prefix = split + "_" + key + "_"
                vals = {}
                for k in f:
                    if not k.startswith(prefix):
                        continue
                    name = k[len(prefix) :]
                    v = f[k]
                    p = v.sum(1)
                    vals[name] = np.c_[((v - target) ** 2).sum(1), losses(hit.astype(float), p)]
                    if name not in ("direct", "full", "history"):
                        continue
                    for cut in (0.1, 0.2, 0.35, 0.5):
                        ix = first(r[ok], t, p >= cut, p)
                        if not len(ix):
                            continue
                        good = ix[hit[ix]]
                        bad = ix[~hit[ix]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=key,
                                cut=cut,
                                rounds=len(ids),
                                calls=len(ix),
                                mean=p[ix].mean(),
                                hits=len(good),
                                false=len(bad),
                                named=(v[good].argmax(1) == who[good]).sum(),
                                lead_ms=np.median(lag[good]) * 1000 / 64 if len(good) else np.nan,
                            )
                        )
                        if key == "hurt" and split == "strict" and name == "full" and cut == 0.2:
                            for a in [*good[:1], *bad[:1]]:
                                print(ids[r[j[a]]], t[a], z["w"][j[a]], p[a], lag[a], v[a].argmax() + 5)
                for ref in ("full", "direct"):
                    score(rows, d, plan, split, key, vals, ["actor", "any", "log"], ref)
    for key, table in [("score", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasekite" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

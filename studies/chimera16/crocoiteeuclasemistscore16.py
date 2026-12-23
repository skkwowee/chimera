"""Round-weighted death and reply checks with first alerts by player."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasemistnet16 import DATA, FILE, OUT, SPLITS, labels, load
from crocoitefeedscore16 import first, units


def canonical(r, t):
    _, ix = np.unique(np.c_[r, t], axis=0, return_index=True)
    return np.isin(np.arange(len(r)), ix)


def main():
    b, z, d, _ = load()
    rows = []
    calls = []
    with np.load(DATA) as f, np.load(FILE) as net:
        a = dict(f)
        q, p = a["q"], a["p"]
        ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
        t = z["t"][b["s"]]
        clean = canonical(r, t)
        hit = a["lag"] <= 128
        print(len(t), clean.sum(), len(np.unique(np.c_[r[q], p, t[q] + a["lag"]][hit], axis=0)))
        groups = units(
            dict(r=ids),
            r[q],
            dict(all=q >= 0, canonical=clean[q], aimed=a["view"][:, 0] >= 0.25, silent=a["terms"][:, 0] > 0),
        )
        for split in SPLITS:
            for key, y in labels(a).items():
                prefix = split + "_" + key + "_"
                pred = {j[len(prefix) :]: net[j] for j in net if j.startswith(prefix)}
                costs = {name: losses(y.astype(float), v) for name, v in pred.items()}
                for ref in ("full", "support", "shot", "view"):
                    if ref in pred:
                        score(
                            rows,
                            d,
                            groups if ref == "full" else {"all": groups["all"]},
                            split,
                            key,
                            costs,
                            ["brier", "log"],
                            ref,
                        )
                for name in ("view", "full"):
                    v = pred[name]
                    for cut in (0.01, 0.025, 0.05, 0.1) if key == "reply" else (0.15, 0.3, 0.45, 0.6):
                        ix = first(r[q], t[q], v >= cut, v)
                        if not len(ix):
                            continue
                        u = ix[y[ix]]
                        miss = ix[~y[ix]]
                        lag = a["lag"]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=key,
                                cut=cut,
                                total=len(ids),
                                flags=len(ix),
                                forecast=v[ix].mean(),
                                hits=len(u),
                                false=len(miss),
                                lead_ms=np.median(lag[u]) * 1000 / 64 if len(u) else np.nan,
                                over_half=(lag[u] > 32).sum(),
                                reply=a["reply"][u].sum(),
                            )
                        )
                        if split == "strict" and key == "death" and name == "full" and cut == 0.45:
                            for l in (u, miss):
                                if len(l):
                                    j = l[0]
                                    print(ids[r[q[j]]], t[q[j]], p[j], v[j], lag[j], a["reply"][j])
            print(split)
    for name, table in dict(score=rows, calls=calls).items():
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasemist" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

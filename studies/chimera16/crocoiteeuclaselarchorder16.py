"""Score competing first-damage events including quiet pairs and time ties."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import score
from crocoiteeuclaselarchrace16 import DATA, FILE, OUT, SPLITS, load
from crocoitefeedscore16 import first, units


def complete(p):
    return np.c_[p, 1 - p.sum(1)]


def main():
    b, z, d, plan = load()
    rows = []
    calls = []
    with np.load(DATA) as a, np.load(FILE) as f:
        q = a["q"]
        ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
        t = z["t"][b["s"]][q]
        valid = ~a["tied"]
        aimed = a["base"][:, 13] >= 0.25
        plan = units(dict(r=ids), r[q], dict(all=valid, aimed=valid & aimed))
        y = complete(a["first"].astype(float))
        stamps = np.stack([a["support"], a["incoming"], a["outgoing"]], 1)
        for split in SPLITS:
            k = split + "_"
            val = {}
            for key in f:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                p = complete(f[key])
                squared = (p - y) ** 2
                val[name] = np.c_[squared.sum(1), -np.log((p * y).sum(1).clip(1e-12)), squared[:, :3]]
                if name not in ("full", "cue"):
                    continue
                for j, target in enumerate(("ally", "rival", "focal")):
                    risk = p[:, j]
                    for cut in (0.35, 0.55, 0.7):
                        ix = first(r[q], t, risk >= cut, risk)
                        use = ix[valid[ix]]
                        if not len(use):
                            continue
                        hit = use[y[use, j] > 0]
                        other = use[y[use, j] == 0]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=target,
                                cut=cut,
                                n=len(ix),
                                ties=len(ix) - len(use),
                                forecast=risk[use].mean(),
                                hits=len(hit),
                                miss=len(other),
                                quiet=int(y[other, 3].sum()),
                                lead_ms=np.median(stamps[hit, j]) * 1000 / 64 if len(hit) else np.nan,
                            )
                        )
                        if split == "strict" and name == "full" and j == 0 and cut == 0.55:
                            for i in [*hit[:1], *other[:1]]:
                                print(ids[r[q[i]]], t[i], a["p"][i], a["rival"][i], p[i], stamps[i])
            for ref in ("full", "move"):
                score(rows, d, plan, split, "race", val, ["joint", "log", "ally", "rival", "focal"], ref)
            print(split)
    for key, table in [("order", rows), ("alarms", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaselarch" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Integrated win probabilities after an observed pickup and direct comparisons."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasekitevalue16 import FILE, OUT, SPLITS, load
from crocoitefeedscore16 import first, units


def main():
    z, y, sight, d = load()
    ids, r = np.unique(z["r"], return_inverse=True)
    t = z["t"]
    lag = z["plant"] - t
    plant = lag <= 768
    plan = units(dict(r=ids), r, dict(all=r >= 0, late=t - z["drop"] >= 64))
    rows = []
    calls = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            for target, truth in (("win", y["win"]), ("plant", plant.astype(float))):
                vals = {}
                for key in f:
                    if not key.startswith(k):
                        continue
                    if key.endswith("_plant") != (target == "plant"):
                        continue
                    name = key[len(k) :].removesuffix("_" + target)
                    p = f[key]
                    assert np.all((p > 0) & (p < 1))
                    vals[name] = losses(truth, p)
                    if target == "plant" and name in ("pressure", "carrier", "cover"):
                        for cut in (0.2, 0.4, 0.6):
                            ix = first(r, t, p >= cut, p)
                            if not len(ix):
                                continue
                            good = ix[plant[ix]]
                            bad = ix[~plant[ix]]
                            calls.append(
                                dict(
                                    split=split,
                                    model=name,
                                    cut=cut,
                                    calls=len(ix),
                                    mean=p[ix].mean(),
                                    hits=len(good),
                                    false=len(bad),
                                    lead_s=np.median(lag[good]) / 64 if len(good) else np.nan,
                                )
                            )
                            if name == "carrier" and cut == 0.4 and split == "strict":
                                for j in [*good[:1], *bad[:1]]:
                                    print(ids[r[j]], t[j], p[j], lag[j])
                for ref in ("pressure", "carrier", "cover"):
                    score(rows, d, plan, split, "price", vals, [target, target + "_log"], ref)
    for key, table in [("result", rows), ("plant", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasekite" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

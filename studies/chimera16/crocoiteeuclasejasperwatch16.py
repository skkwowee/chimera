"""First flag per development round. Estimate reply coverage, missed wounds,
lead times and whether the highest-risk rival was the one who answered."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import load
from crocoiteeuclasejaspercue16 import FILE as CUE
from crocoiteeuclasejaspernet16 import FILE as NET
from crocoiteeuclasejaspernet16 import OUT, SPLITS, extra
from crocoiteeuclasejasperreact16 import FILE as REACT
from crocoiteeuclasejasperstage16 import FILE as STAGE
from crocoitefeedscore16 import first


def main():
    rows = []
    b, z, d, _ = load()
    s = b["s"]
    rnd = z["r"][s]
    tick = z["t"][s]
    n = len(np.unique(rnd))
    i = np.arange(len(s))
    p = b["killer"]
    lag = b["lag"][i, p]
    target = b["y"][i, p].argmax(1)
    prior = extra(b)["fire"][i, p]
    damage = b["give"][i, p].min(1)
    access = b["x"][i, p, :, 10].any(1)
    for file, modes in [
        (NET, ["zero", "fire"]),
        (CUE, ["shot", "step", "live"]),
        (STAGE, ["staged", "base"]),
        (REACT, ["motion", "audio", "response"]),
    ]:
        with np.load(file) as a:
            for split in SPLITS:
                for mode in modes:
                    pred = a[split + "_" + mode]
                    likely = pred[:, 21:26].argmax(1)
                    for h, col, cut in [(32, 35, 0.2), (128, 38, 0.2), (128, 38, 0.4), (128, 38, 0.6)]:
                        prob = pred[:, col]
                        ix = first(rnd, tick, prob >= cut, prob)
                        hit = ix[lag[ix] <= h]
                        miss = ix[lag[ix] > h]
                        if not len(hit):
                            continue
                        correct = likely[hit] == target[hit]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                h=h,
                                cut=cut,
                                n=n,
                                alerts=len(ix),
                                coverage=len(ix) / n,
                                forecast=prob[ix].mean(),
                                observed=len(hit) / len(ix),
                                hits=len(hit),
                                false_alerts=len(miss),
                                wounded_misses=(damage[miss] <= h).sum(),
                                lead=np.median(lag[hit]) / 64,
                                no_line=(~access[ix]).sum(),
                                no_line_hits=(~access[hit]).sum(),
                                top_two_second_actor_correct=correct.sum(),
                            )
                        )
                        if split == "strict" and cut == 0.4 and mode in ("fire", "shot", "step", "response"):
                            for k in np.r_[hit[correct][:1], hit[~correct][:1], miss[:1]]:
                                a0 = likely[k]
                                print(
                                    mode,
                                    round(prob[k], 4),
                                    lag[k],
                                    damage[k],
                                    target[k] == a0,
                                    access[k],
                                    prior[k, a0, 6:12].astype(int),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejasperwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

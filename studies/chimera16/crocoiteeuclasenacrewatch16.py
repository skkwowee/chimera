"""Replay trade alerts. Select before inspecting label and tie status."""

import numpy as np
import pandas as pd
from crocoiteeuclasenacrerank16 import BEND, CAL, CHAIN, OUT, REACT, SPLITS, labels, load
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    rows = []
    with np.load(CAL) as c, np.load(CHAIN) as a, np.load(BEND) as f, np.load(REACT) as e:
        for split in SPLITS:
            k = split + "_"
            prob = dict(
                raw=c[k + "raw"],
                platt=c[k + "platt"],
                gate=c[k + "gate"],
                shared=a[k + "shared"],
                direct=a[k + "direct"],
                round=f[k + "round"],
                near=e[k + "near"],
                cue=e[k + "cue"],
                constant=e[k + "constant"],
                wrong=e[k + "wrong"],
            )
            for name, p in prob.items():
                for cut in (0.08, 0.12, 0.2):
                    ix = first(r, t, p >= cut, p)
                    hit = ix[trade[ix]]
                    miss = ix[~trade[ix] & ~tie[ix]]
                    rows.append(
                        dict(
                            split=split,
                            mode=name,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(np.unique(r)),
                            mean=p[ix].mean(),
                            precision=len(hit) / len(ix),
                            hits=len(hit),
                            false=len(miss),
                            ties=tie[ix].sum(),
                            streak=streak[miss].sum(),
                            few=(times[miss, 1] > 128).sum(),
                            first=np.median(times[hit, 0]) / 64,
                            second=np.median(times[hit, 1]) / 64,
                        )
                    )
                    if split == "strict" and cut == 0.12 and name in ("shared", "near", "cue"):
                        for j in np.r_[hit[:1], miss[streak[miss]][:1], miss[:1]]:
                            print(name, p[j], times[j, :2], trade[j], streak[j])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenacrewatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

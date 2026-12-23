"""First alert per round for two more gun deaths or an immediate answer."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import BASE, LAW, OUT, PATH, SPLITS, load
from crocoitefeedscore16 import first


def main():
    rows = []
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    rnd = z["r"][b["s"]]
    tick = z["t"][b["s"]]
    n = len(np.unique(rnd))
    multi = times[:, 1] <= 128
    with np.load(PATH) as a, np.load(LAW) as f, np.load(BASE) as c:
        for split in SPLITS:
            key = split + "_"
            for mode, p, y, eligible in [
                ("role", a[key + "role"][:, 31], trade, ~tie),
                ("global", a[key + "global"][:, 31], trade, ~tie),
                ("half", f[key + "half"][:, 33], multi, rnd >= 0),
                ("project", c[key + "project"][:, 33], multi, rnd >= 0),
            ]:
                for cut in (0.04, 0.08, 0.12, 0.2) if mode in ("role", "global") else (0.1, 0.2, 0.3, 0.4):
                    ix = first(rnd, tick, (p >= cut) & eligible, p)
                    if not len(ix):
                        continue
                    hit = ix[y[ix]]
                    miss = ix[~y[ix]]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            forecast=p[ix].mean(),
                            observed=y[ix].mean(),
                            hits=len(hit),
                            false_alerts=len(miss),
                            none=(times[miss, 0] > 128).sum(),
                            one=((times[miss, 0] <= 128) & ~multi[miss]).sum(),
                            other_multi=multi[miss].sum(),
                            lead_first=np.median(times[hit, 0]) / 64 if len(hit) else np.nan,
                            lead_second=np.median(times[hit, 1]) / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.2:
                        for j in np.r_[hit[:2], miss[:2]]:
                            print(mode, round(p[j], 4), times[j, :2], trade[j], streak[j])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigowatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

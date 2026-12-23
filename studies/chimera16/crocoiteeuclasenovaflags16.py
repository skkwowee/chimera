"""First spectator alerts per round at fixed cuts, retaining tied outcomes as unknown."""

import numpy as np
import pandas as pd
from crocoiteeuclasenovascore16 import OUT, SPLITS, labels, load, path
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    trade, _, times, _, tie = labels(b, z)
    y = b["y"].any(2)
    rows = []
    for mode in ("base", "full", "geometry", "wrong", "burst", "steady", "swapped"):
        with np.load(path("law" + mode)) as f:
            for split in SPLITS:
                k = split + "_"
                risk = f[k + "raw"]
                victim = risk.argmax(1)
                row = np.arange(len(r))
                killer = b["killer"]
                assert b["alive"][row, victim].all()
                for panel, prob, obs, lag, cuts in (
                    ("victim", risk[row, victim], y[row, victim], b["lag"][row, victim], (0.35, 0.5, 0.65, 0.8)),
                    ("return", f[k + "time"][:, -1], y[row, killer], b["lag"][row, killer], (0.2, 0.35, 0.5, 0.65)),
                    ("trade", f[k + "trade"][:, -1, 0], trade, times[:, 1], (0.05, 0.1, 0.15, 0.2)),
                ):
                    for cut in cuts:
                        flag = first(r, t, prob >= cut, prob)
                        ix = flag[~tie[flag]] if panel == "trade" else flag
                        if not len(ix):
                            continue
                        hit = ix[obs[ix]]
                        miss = ix[~obs[ix]]
                        rows.append(
                            dict(
                                split=split,
                                model=mode,
                                target=panel,
                                cut=cut,
                                rounds=len(ids),
                                flagged=len(flag),
                                unknown=len(flag) - len(ix),
                                mean=prob[ix].mean(),
                                hits=len(hit),
                                false=len(miss),
                                lead_ms=np.median(lag[hit]) * 1000 / 64 if len(hit) else np.nan,
                                long=(lag[hit] > 32).sum(),
                            )
                        )
                        if (
                            split == "strict"
                            and mode in ("full", "burst")
                            and (panel, cut) in [("victim", 0.65), ("trade", 0.15), ("return", 0.5)]
                        ):
                            for pool in (hit, miss):
                                for h in pool[:1]:
                                    print(mode, panel, ids[r[h]], t[h], victim[h], killer[h], prob[h], lag[h], obs[h])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenovaflags.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

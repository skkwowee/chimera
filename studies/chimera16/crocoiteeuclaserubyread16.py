"""Evaluate which player is about to be caught facing away without cover.
Use the highest scored directed link, selecting before looking at events."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import load, score
from crocoiteeuclaserubynet16 import ANGLE, FILE, MODES, OUT, SPLITS
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    r = z["r"][b["s"]]
    t = z["t"][b["s"]]
    ids, inv = np.unique(r, return_inverse=True)
    rows = []
    watch = []
    with np.load(ANGLE) as f:
        future = f["open"].reshape(len(r), 50, 4)
    y = future.any(2)
    kill = b["y"].reshape(len(r), 50).astype(bool)
    active = units(dict(r=ids), inv, dict(event=y.any(1)))
    print("event pairs, rows, rounds", y.sum(), y.any(1).sum(), np.unique(r[y.any(1)]).size)
    with np.load(FILE) as a:
        for split in SPLITS:
            costs = {}
            ranks = {}
            for mode in MODES:
                p = a[split + "_" + mode + "_aux"].reshape(len(r), 50).astype(float)
                assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
                pick = p.argmax(1)
                idx = np.arange(len(r))
                risk = p[idx, pick]
                correct = y[idx, pick]
                ranks[mode] = np.c_[~correct, 1 - (y * p).sum(1) / p.sum(1).clip(1e-12)]
                costs[mode] = np.c_[((p - y) ** 2).sum(1), -np.log(np.where(y, p, 1 - p).clip(1e-12)).sum(1)]
                if mode != "open":
                    continue
                for cut in (0, 0.05, 0.1, 0.15, 0.25, 0.4):
                    ix = first(r, t, risk >= cut, risk)
                    if not len(ix):
                        continue
                    h = ix[correct[ix]]
                    miss = ix[~correct[ix]]
                    lead = 8 * (1 + future[h, pick[h]].argmax(1))
                    lag = b["lag"][h, pick[h] // 5]
                    falls = kill[h, pick[h]]
                    assert (lag[falls] > lead[falls]).all()
                    watch.append(
                        dict(
                            split=split,
                            cut=cut,
                            n=len(ix),
                            coverage=len(ix) / len(ids),
                            mean=risk[ix].mean(),
                            hits=len(h),
                            precision=len(h) / len(ix),
                            false=len(miss),
                            other=y[miss].any(1).sum(),
                            killed=falls.sum(),
                            falsekill=kill[miss, pick[miss]].sum(),
                            lead=np.median(lead) / 64 if len(h) else np.nan,
                            death=np.median(lag[falls]) / 64 if falls.any() else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.1:
                        for j in np.r_[h[falls][:1], h[~falls][:1], miss[:1]]:
                            print(j, risk[j], future[j, pick[j]], kill[j, pick[j]], b["lag"][j, pick[j] // 5])
            score(rows, d, {"all": plan["all"]}, split, "proxy", costs, ["brier", "log"], "open")
            score(rows, d, active, split, "given", ranks, ["miss", "share_loss"], "open")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserubyread.csv", index=False, float_format="%.10f")
    pd.DataFrame(watch).to_csv(OUT / "crocoiteeuclaserubywatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

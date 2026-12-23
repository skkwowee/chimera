"""Fixed replay budget. Select the strongest preplant snapshot in each
round retrospectively, then rank rounds. This cannot run as a live alert."""

import numpy as np
import pandas as pd
from crocoiteeuclasespinelcal16 import FILE as CAL
from crocoiteeuclasetopazbank16 import ANGLE, FILE, OUT, SPLITS, load
from crocoiteeuclasetopazbank16 import BASE as PROXY
from crocoiteeuclasetopazbank16 import bank as collect
from crocoiteeuclasetopazcue16 import FILE as CUE


def gates(c):
    g = {k: c[k].reshape(-1, 50, 12) for k in ("joint", "wrong", "old", "back")}
    x = g["joint"]
    return dict(
        base=1,
        gate=x[:, :, 5],
        hp=1 - x[:, :, 0],
        hit=1 - x[:, :, 2],
        aim=1 - x[:, :, 3],
        soft=0.5 + 0.5 * x[:, :, 5],
        **{k: v[:, :, 5] for k, v in g.items() if k != "joint"},
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    series = d.series.to_numpy()[ids]
    _, group = np.unique(series, return_inverse=True)
    rng = np.random.default_rng(9912)
    counts = rng.multinomial(len(np.unique(group)), np.ones(group.max() + 1) / (group.max() + 1), size=3000)
    with np.load(ANGLE) as a:
        future = a["actual"].reshape(len(r), 50, 4)
    y = future.any(2) & ~future[:, :, 0]
    kill = b["y"].reshape(len(r), 50).astype(bool)
    sustain = (future[:, :, 1:] & future[:, :, :-1]).any(2)
    rows = []
    with np.load(FILE) as a, np.load(PROXY) as f, np.load(CUE) as c, np.load(CAL) as cal:
        filters = gates(c)
        with np.load(ANGLE) as labels:
            eligible = labels["eligible"].reshape(len(r), 50)
        for split in SPLITS:
            key = split + "_"
            prior, _ = collect(a, f, key)
            prior["cal"] = cal[key + "top"]
            bank = {
                name + "_" + gate: prior[name] * v
                for name in ("strong", "single", "cal")
                for gate, v in filters.items()
            }
            for budget in (50, 100, 200, 400):
                selected = {}
                for name, p in bank.items():
                    q = p * eligible
                    pick = q.argmax(1)
                    risk = q.max(1)
                    ix = np.lexsort((np.arange(len(r)), -risk, r))
                    best = ix[np.unique(r[ix], return_index=True)[1]]
                    keep = best[np.argsort(-risk[best], kind="stable")[:budget]]
                    assert len(np.unique(r[keep])) == budget and risk[keep].min() > 0
                    hit = y[keep, pick[keep]]
                    h = keep[hit]
                    lead = 8 * (1 + future[h, pick[h]].argmax(1))
                    falls = kill[h, pick[h]]
                    selected[name] = dict(
                        n=budget,
                        hits=len(h),
                        precision=hit.mean(),
                        mean_score=risk[keep].mean(),
                        sustained=sustain[h, pick[h]].sum(),
                        early=future[keep, pick[keep], 0].sum(),
                        killed=falls.sum(),
                        first=np.median(lead) / 64 if len(h) else np.nan,
                        death=np.median(b["lag"][h[falls], pick[h[falls]] // 5]) / 64 if falls.any() else np.nan,
                    )
                    # Fixed selection uncertainty, clustered on series.
                    group_id = group[r[keep]]
                    den = counts @ np.bincount(group_id, minlength=counts.shape[1])
                    num = counts @ np.bincount(group_id, weights=hit, minlength=counts.shape[1])
                    selected[name]["draws"] = num / den.clip(min=1)
                    if name == "strong_gate" and split == "strict" and budget == 100:
                        for j in np.r_[h[falls][:1], h[~falls][:1], keep[~hit][:1]]:
                            print(j, risk[j], future[j, pick[j]], kill[j, pick[j]], b["lag"][j, pick[j] // 5])
                ref = selected["strong_gate"]["draws"]
                for name, metrics in selected.items():
                    low, high = np.quantile(ref - metrics.pop("draws"), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            mode=name,
                            **metrics,
                            gain=selected["strong_gate"]["precision"] - metrics["precision"],
                            low=low,
                            high=high,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetopazreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

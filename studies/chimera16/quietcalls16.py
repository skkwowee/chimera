"""First quiet alert per player-round, including terminal windows.
Quiet means no own gunfire or HP loss for the previous second. Future
events never determine call timing. Recall counts distinct player-rounds
with a hit within one second of at least one eligible forecast.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def population():
    dev = load_forecasts()[0]
    h = development()[1][: len(dev)]
    r, j = np.where(h[:, -1, :, 5] > 0)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = ~fire.any(1) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    return dev, r[quiet], j[quiet]


def evaluate(dev, r, j, split, models, minimum=1):
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    key = 10 * rd + j
    order = np.lexsort((dev.seconds.to_numpy()[r], key))
    stop = round_limits(dev)[r]
    tick = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    assert ((tick >= 0) & (tick <= stop)).all()
    y = (tick >= minimum) & (tick <= 64)
    eligible = np.unique(key).size
    positive = np.unique(key[y]).size
    rows = []
    for name, v in models.items():
        p = v.reshape(-1)
        assert p.shape == y.shape and ((p >= 0) & (p <= 1)).all()
        for threshold in (0.03, 0.05, 0.1):
            cross = order[p[order] >= threshold]
            call = cross[np.unique(key[cross], return_index=True)[1]]
            count = len(call)
            t = tick[call]
            pred = p[call]
            truth = y[call]
            lead = t[truth]
            error = pred - truth
            bins = np.minimum((pred * 10).astype(int), 9)
            ece = np.abs(np.bincount(bins, weights=error, minlength=10)).sum()
            rows.append(
                dict(
                    split=split,
                    model=name,
                    threshold=threshold,
                    quiet_windows=len(r),
                    eligible_player_rounds=eligible,
                    positive_player_rounds=positive,
                    calls=count,
                    early=((t > 0) & (t < minimum)).sum(),
                    rounds=np.unique(rd[call]).size,
                    coverage=count / eligible,
                    hits=len(lead),
                    false_alarms=(~truth).sum(),
                    late_65_128=(t > 64).sum(),
                    short_round=(stop[call] < 64).sum(),
                    recall=len(lead) / positive,
                    lead16=(lead >= 16).sum(),
                    lead32=(lead >= 32).sum(),
                    median_lead_s=np.median(lead) / 64 if len(lead) else np.nan,
                    precision=truth.mean() if count else np.nan,
                    mean=pred.mean() if count else np.nan,
                    bias=error.mean() if count else np.nan,
                    ece10=ece / count if count else np.nan,
                    brier=(error**2).mean() if count else np.nan,
                )
            )
    return rows


def main():
    dev, r, j = population()
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"quietpeek-{split}-local.npz") as cache:
            np.testing.assert_array_equal([cache["r"], cache["j"]], [r, j])
            rows.extend(evaluate(dev, r, j, split, {k: cache[k] for k in ("base", "stop", "aim", "wrong")}))
    out = pd.DataFrame(rows)
    assert (out.calls == out.hits + out.false_alarms).all()
    out.to_csv(OUT / "quietcalls.csv", index=False)
    print(out.query("split=='maps'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

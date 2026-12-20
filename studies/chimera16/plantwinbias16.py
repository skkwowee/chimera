"""Compare frozen T-win forecasts on the same eligible development windows.
Early/late uses elapsed time from freeze end, first uses the earliest eligible
window per round. Series-round weights are recomputed within each slice.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(dev)] > 0)
    d = dev.iloc[ix].reset_index(drop=True)
    keys = ["series", "demo", "round"]
    sec = d.seconds.to_numpy()
    y = d.win.to_numpy()
    first = sec == d.groupby(keys).seconds.transform("min").to_numpy()
    assert first.sum() == len(d.drop_duplicates(keys)) == 518
    assert len(ix) == 5831
    rows = []
    for split in ("teams", "maps"):
        base = np.load(OUT / f"plantcompete-{split}-local.npz")["win_base"].ravel()
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][ix]
        assert base.shape == ref.shape == y.shape
        for scope, mask in dict(all=sec >= 0, first=first, subsequent=~first).items():
            for phase, g in dict(all=sec >= 0, early=sec < 60, late=sec >= 60).items():
                a = mask & g
                if not a.any():
                    continue
                frame = d.loc[a]
                for mode, w in dict(window=np.ones(a.sum()) / a.sum(), series_round=weights(frame)).items():
                    truth = y[a]
                    row = dict(
                        split=split,
                        scope=scope,
                        phase=phase,
                        weight=mode,
                        windows=a.sum(),
                        rounds=len(frame.drop_duplicates(keys)),
                        series=frame.series.nunique(),
                        observed=w @ truth,
                    )
                    for model, p in [("win_base", base[a]), ("incumbent", ref[a])]:
                        assert ((p >= 0) & (p <= 1)).all()
                        bins = np.minimum((p * 10).astype(int), 9)
                        row[model + "_mean"] = w @ p
                        row[model + "_bias"] = w @ (p - truth)
                        row[model + "_brier"] = w @ ((p - truth) ** 2)
                        row[model + "_ece10"] = np.abs(np.bincount(bins, weights=w * (p - truth))).sum()
                    row["incumbent_gain"] = row["win_base_brier"] - row["incumbent_brier"]
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantwinbias.csv", index=False)
    print(out.query("scope=='all' or (scope=='first' and phase=='all')").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

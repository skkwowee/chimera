"""Development diagnostics with fixed odds offsets and descriptive PR curves."""

import numpy as np
import pandas as pd
from sequence15 import EPOCHS
from sklearn.metrics import precision_recall_curve
from swing15 import DEST, load_forecasts, score, weights


def evaluate(frame, y, base, models):
    w = weights(frame)
    rows = []
    for name, p in models.items():
        prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
        gain = ((y - base) ** 2 - (y - p) ** 2) * w
        by_series = pd.Series(gain).groupby(frame.series.to_numpy()).sum() * frame.series.nunique()
        assert len(by_series) == 16
        boot = np.random.default_rng(1515).choice(by_series.to_numpy(), size=(20000, len(by_series))).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        metrics = score(frame, y, p)
        np.testing.assert_allclose(by_series.mean(), w @ ((y - base) ** 2) - metrics["brier"], atol=1e-12)
        rows.append(
            dict(
                recipe=name,
                **metrics,
                recall_at_two_thirds=rec[prec >= 2 / 3].max(),
                gain=by_series.mean(),
                lower=lo,
                upper=hi,
                improved=int((by_series > 0).sum()),
            )
        )
    return pd.DataFrame(rows)


def data():
    d, labels, models = load_forecasts()
    valid = labels < 3
    p = models["candidate"]["endpoint"][valid].astype(float)
    return d[valid], (labels[valid] != 1).astype(int), p[:, [0, 2]].sum(1) / p[:, :3].sum(1), valid


def main():
    frame, y, base, valid = data()
    seq = np.load(DEST / "seq-17-1-1.npy")[:, EPOCHS.index(12), valid].mean(0)
    models = {}
    for name, p in [("pool18", base), ("blend", (seq + base) / 2), ("direct", seq)]:
        models[name] = p
        for shift in [0.1, 0.2, 0.3]:
            models[f"{name}+{shift}"] = p / (p + (1 - p) * np.exp(-shift))
    result = evaluate(frame, y, base, models)
    for table, n in [("swing", 169), ("sequence", 73)]:
        df = pd.read_csv(DEST / f"{table}.csv").set_index("recipe")
        assert len(df) == n and df.index.is_unique and np.isfinite(df.to_numpy()).all()
        for col in df.columns:
            np.testing.assert_allclose(df.loc["pool18", col], result.iloc[0][col])
            if table == "sequence":
                np.testing.assert_allclose(df.loc["seq-17-1-1-12-0.5", col], result.iloc[4][col])
    for start in [0, 4, 8]:
        assert result.ap[start : start + 4].std() < 1e-12
    result.to_csv(DEST / "compare.csv", index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

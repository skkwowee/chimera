"""Produce equal-series out-of-fold comparisons and anonymous prediction traces."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/chimera12")
KINDS = ["state", "snapshot", "history", "multi"]
ACTIONS = ["move", "turn", "area", "crouch", "walk"]


def interval(v):
    return np.quantile(np.random.default_rng(1212).choice(v, (20000, len(v))).mean(1), [0.025, 0.975]).tolist()


def summarize(df, cols):
    r = df.groupby(["fold", "series", "demo", "round"])[cols].mean()
    return r.groupby(level=[0, 1]).mean()


def compare(t, a, b):
    diff = t[a] - t[b]
    return dict(
        gain=diff.mean(), series_wins=int((diff > 0).sum()), interval=interval(diff.groupby(level=0).mean().to_numpy())
    )


def main():
    d = pd.read_csv(ROOT / "rows.csv")
    y = np.load(ROOT / "behavior.npy")
    for col in ["rate", *KINDS]:
        d[col] = np.nan
    acts = np.zeros(y.shape)
    base = np.zeros(y.shape)
    for fold in range(8):
        ix = np.flatnonzero(d.fold == fold)
        for kind in KINDS:
            probs = []
            aux = []
            for seed in (12, 42, 112):
                with np.load(ROOT / "fits" / f"{kind}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(ix, z["index"])
                    probs.append(z["win"])
                    if kind == "multi":
                        aux.append(z["behavior"])
                        base[ix] = z["base"]
                        d.loc[ix, "rate"] = float(z["rate"])
            d.loc[ix, kind] = np.mean(probs, axis=0)
            if aux:
                acts[ix] = np.mean(aux, axis=0)
    cols = ["rate", *KINDS]
    assert d[cols].notna().all().all()
    d.to_csv(ROOT / "predictions.csv", index=False)
    raw = d.copy()
    d[cols] = d[cols].sub(d.win, axis=0) ** 2
    t = summarize(d, cols)
    t.to_csv(ROOT / "series.csv")
    report = dict(
        windows=len(d), rounds=d.groupby(["demo", "round"]).ngroups, brier=t.mean().to_dict(), tests={}, behavior={}
    )
    for a, b in [
        ("state", "multi"),
        ("snapshot", "multi"),
        ("snapshot", "history"),
        ("history", "multi"),
        ("state", "snapshot"),
    ]:
        report["tests"][a + "_minus_" + b] = compare(t, a, b)
    for j, name in enumerate(ACTIONS):
        mask = y[:, :, j] >= 0
        v = d[["fold", "series", "demo", "round"]].copy()
        for col, p in [("model", acts), ("prevalence", base)]:
            v[col] = np.where(mask, (p[:, :, j] - y[:, :, j]) ** 2, 0).sum(1) / np.maximum(mask.sum(1), 1)
        scores = summarize(v[mask.any(1)], ["model", "prevalence"])
        report["behavior"][name] = dict(
            players=int(mask.sum()), **scores.mean().to_dict(), **compare(scores, "prevalence", "model")
        )
    np.savez_compressed(ROOT / "aux.npz", prob=acts, base=base)
    raw["change"] = (
        raw.groupby(["demo", "round"]).multi.diff().where(raw.groupby(["demo", "round"]).seconds.diff() == 5)
    )
    report["mean_absolute_five_second_change"] = raw.change.abs().mean()
    print(json.dumps(report, indent=2, allow_nan=False))
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

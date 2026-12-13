"""Independent label reconstruction by keyed lookup and weighted scoring of all saved fits."""

import json

import numpy as np
import pandas as pd
from next_balance import DEST, KINDS, ROOT, SEEDS


def weighted(d, loss):
    rows = d.groupby(["series", "demo", "round"]).series.transform("size")
    rounds = d.drop_duplicates(["series", "demo", "round"]).series.value_counts()
    weights = 1 / (rows.to_numpy() * rounds.loc[d.series].to_numpy())
    return np.average(loss, axis=0, weights=weights)


def main():
    d = pd.read_csv(ROOT / "rows.csv")
    h = np.load(ROOT / "history.npy", mmap_mode="r")
    live = h[:, -1, :, 5] > 0
    net = live[:, :5].sum(1) - live[:, 5:].sum(1)
    lookup = {(r.series, r.demo, r.round, r.seconds): r.Index for r in d.itertuples()}
    ix = []
    labels = []
    for r in d.itertuples():
        j = lookup.get((r.series, r.demo, r.round, r.seconds + 5))
        if j is not None:
            ix.append(r.Index)
            labels.append(int(net[j] > net[r.Index]) - int(net[j] < net[r.Index]) + 1)
    ix = np.array(ix)
    labels = np.array(labels)
    df = d.iloc[ix]
    with np.load(DEST / "held.npz") as held:
        np.testing.assert_array_equal(ix, held["idx"])
        np.testing.assert_array_equal(labels, held["labels"])
        p = held["p"]
    for fold in range(8):
        active = df.fold.to_numpy() == fold
        for k, name in enumerate(KINDS):
            pred = []
            for seed in SEEDS:
                with np.load(DEST / f"{name}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(ix[active], z["idx"])
                    assert np.isfinite(z["p"]).all() and z["p"].min() >= 0
                    np.testing.assert_allclose(z["p"].sum(1), 1, atol=2e-7)
                    pred.append(z["p"].astype(float))
            np.testing.assert_allclose(p[active, k], np.mean(pred, axis=0), atol=1e-7)
    scores = json.loads((DEST / "results.json").read_text())
    loss = 1 + (p * p).sum(2) - 2 * p[np.arange(len(ix)), :, labels]
    for task in ["multiclass", "any_swing", "direction_given_swing"]:
        if task == "multiclass":
            v = weighted(df, loss)
        if task == "any_swing":
            v = weighted(df, ((1 - p[:, :, 1]) - (labels != 1)[:, None]) ** 2)
        if task == "direction_given_swing":
            take = labels != 1
            v = weighted(df[take], ((p[:, :, 0] / (p[:, :, 0] + p[:, :, 2]) - (labels == 0)[:, None]) ** 2)[take])
        np.testing.assert_allclose(v, [scores[task]["brier"][name] for name in KINDS], rtol=0, atol=1e-12)
    result = {}
    for name, keep in {
        "early": df.seconds <= 30,
        "mid": df.seconds.between(35, 60),
        "late": df.seconds > 60,
        "all_alive": live[ix].all(1),
        "equal_count": net[ix] == 0,
        "unequal_count": net[ix] != 0,
    }.items():
        result[name] = dict(
            windows=int(keep.sum()),
            series=df[keep].series.nunique(),
            brier=dict(zip(KINDS, weighted(df[keep], loss[keep]), strict=True)),
        )
        print(name, result[name])
    (DEST / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

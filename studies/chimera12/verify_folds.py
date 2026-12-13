"""Verify model test indices, current score integrity, pairing exclusions and reported losses."""

import json

import numpy as np
import pandas as pd
from expand import DEST, KINDS, ROOT, SEEDS, pair, split
from train import KINDS as PRIMARY


def main():
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in [ROOT, ROOT / "extra"]], ignore_index=True)
    d["pair"] = d.demo.map(pair)
    assert not d.duplicated(["series", "demo", "round", "seconds"]).any()
    assert d.groupby(["series", "demo", "round"]).win.nunique().eq(1).all()
    assert d[d.fold >= 0].groupby("pair").fold.nunique().eq(1).all()
    h = np.concatenate([np.load(p / "history.npy") for p in [ROOT, ROOT / "extra"]])
    score = h[:, :, :, 9].reshape(-1, 17, 2, 5)
    assert (score == score[:, 0:1, :, 0:1]).all()
    np.testing.assert_array_equal(score[:, 0, :, 0].sum(1), d["round"].values - 1)
    for folder, kinds in [(ROOT, PRIMARY), (DEST, KINDS)]:
        frame = pd.read_csv(folder / "predictions.csv")
        report = json.loads((folder / "metrics.json").read_text())
        metadata = ["series", "demo", "round", "seconds", "fold", "win"]
        pd.testing.assert_frame_equal(frame[metadata], d.loc[d.fold >= 0, metadata])
        weights = 1 / frame.groupby(["series", "demo", "round"]).win.transform("size")
        weights /= (
            frame[["series", "demo", "round"]].drop_duplicates().groupby("series").size().reindex(frame.series).values
        )
        weights /= frame.series.nunique()
        assert np.isclose(weights.sum(), 1)
        for fold in range(8):
            tr, te = split(d, fold)
            if folder == ROOT:
                tr = tr[tr < len(frame)]
            assert not np.intersect1d(tr, te).size
            for kind in kinds:
                values = []
                for seed in SEEDS:
                    sub = folder / "fits" if folder == ROOT else folder
                    with np.load(sub / f"{kind}-{seed}-{fold}.npz") as z:
                        np.testing.assert_array_equal(z["index"], te)
                        np.testing.assert_allclose(z["rate"], d.loc[tr, "win"].mean(), atol=1e-7)
                        values.append(z["win"])
                np.testing.assert_allclose(frame.loc[te, kind], np.mean(values, axis=0), atol=1e-7)
        for kind in kinds:
            loss = weights @ ((frame.win - frame[kind]) ** 2)
            np.testing.assert_allclose(loss, report["brier"][kind], rtol=0, atol=1e-12)
        print(folder, "verified", len(kinds) * 8 * len(SEEDS), "fits")


if __name__ == "__main__":
    main()

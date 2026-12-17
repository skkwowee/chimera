"""Compare next-state distillation to hard winner training on identical replay folds."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, SEEDS, development, load_forecasts, windows
from value16 import MODES

# isort: split
from firstweight15 import interval
from swing15 import weights


def main(test=False, matched=False):
    dev, _, models = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    quiet = dev[g["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    samples = dict(all=dev, first=first, quiet=quiet, stable=dev[g["stable"]], changed=dev[g["changed"]])
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:
        pred = {}
        for name in MODES:
            a = np.load(OUT / f"value-{split}-{name}.npy") if not test else np.full((len(SEEDS), len(dev)), 0.5)
            assert a.shape == (len(SEEDS), len(dev)) and a.min() >= 0 and a.max() <= 1
            pred[name] = a.mean(0)
        if matched:
            for key in ("matched", "halfway"):
                a = np.load(OUT / f"mask-{split}-{key}.npy")
                assert a.shape == (len(SEEDS), len(dev)) and a.min() >= 0 and a.max() <= 1
                pred[key] = a.mean(0)
        pred["hard"] = np.load(OUT / f"short-{split}-person.npy").mean(0)
        pred["widepool"] = np.load(DEST / f"widepool{suffix}-moving.npy").mean(0)
        if split == "teams":
            pred["incumbent"] = models["candidate"]["win"][:, 1].astype(float)
        for sample, frame in samples.items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "quiet" else np.full(len(ix), 1 / len(ix))
            y = frame.win.to_numpy()
            points = {k: v[ix] for k, v in pred.items()}
            if sample != "all":
                assert (prev[ix] >= 0).all()
                points["prior"] = pred["person"][prev[ix]]
            pairs = [(k, "person") for k in points if k != "person"] + [("hard", k) for k in ["five", "twenty", "now"]]
            if matched:
                pairs = [
                    ("now", "matched"),
                    ("five", "halfway"),
                    ("matched", "halfway"),
                    ("matched", "person"),
                    ("halfway", "person"),
                ]
            for a, b in pairs:
                old = (points[a] - y) ** 2
                p = points[b]
                new = (p - y) ** 2
                prob = np.clip(p, 1e-7, 1 - 1e-7)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        observed=w @ y,
                        predicted=w @ p,
                        log_loss=-w @ (y * np.log(prob) + (1 - y) * np.log1p(-prob)),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    report = pd.DataFrame(rows)
    assert len(report) == (50 if matched else 123) and np.isfinite(report.select_dtypes("number")).all().all()
    np.testing.assert_allclose(report.reference - report.brier, report.gain, atol=1e-10)
    ref = pd.read_csv(OUT / "short.csv")
    for row in report[report.control == "hard"].itertuples():
        x = ref[(ref.split == row.split) & (ref["sample"] == row.sample)]
        np.testing.assert_allclose(x.brier.to_numpy(), row.reference, atol=1e-9)
    if not test:
        report.to_csv(OUT / ("mask.csv" if matched else "value.csv"), index=False)
    print(report[report["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main("--test" in sys.argv, "--matched" in sys.argv)

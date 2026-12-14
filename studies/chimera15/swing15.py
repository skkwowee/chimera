"""Direct five-second change probability on team-excluded development folds."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chimera14"))
from features14 import OUT
from reliability14 import weights
from search14 import design, fit, round_weights
from six14 import load_forecasts
from sklearn.metrics import average_precision_score
from unseen14 import partition

DEST = Path("outputs/chimera15")
STAGES = [50, 100, 180, 300]


def score(frame, y, p):
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    w = weights(frame)
    calls = p > 0.5
    hits = w @ (calls * y)
    losses = (p - y) ** 2
    return dict(
        brier=w @ losses,
        ap=average_precision_score(y, p, sample_weight=w),
        precision=hits / (w @ calls) if calls.any() else np.nan,
        recall=hits / (w @ y),
        prevalence=w @ y,
        mean=w @ p,
    )


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    dev, labels, models = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    valid = labels < 3
    frame = dev[valid]
    truth = (labels[valid] != 1).astype(int)
    target = np.where(y < 3, (y != 1).astype(int), -1)
    p = models["candidate"]["endpoint"][valid].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    rows = [dict(recipe="pool18", **score(frame, truth, base))]
    print(rows[0], flush=True)
    splits = [partition(d, f) for f in range(8)]
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), dev.index)
    for kind in ["space", "activeW", "syncW", "rhythmW", "quietW", "neutralW", "localW"]:
        source = "local" if kind in ["neutralW", "localW"] else "rhythm"
        with np.load(OUT / f"{source}_features.npz") as blocks:
            x = design(blocks, kind)
        assert len(x) == len(d)
        for leaves in [7, 15, 4]:
            name = f"{kind}-{leaves}"
            prob = np.full((len(STAGES), len(dev)), np.nan)
            for tr, te in splits:
                prob[:, te] = fit(x, target, tr, te, leaves, STAGES, round_weights(d) if kind.endswith("W") else None)[
                    :, :, 1
                ]
            assert np.isfinite(prob).all()
            np.save(DEST / f"{name}.npy", prob)
            for stage, q in zip(STAGES, prob[:, valid], strict=True):
                for fraction in [1, 0.5]:
                    rows.append(
                        dict(
                            recipe=f"{name}-{stage}-{fraction}",
                            **score(frame, truth, base * (1 - fraction) + q * fraction),
                        )
                    )
            result = pd.DataFrame(rows).sort_values("brier")
            result.to_csv(DEST / "swing.tmp", index=False)
            (DEST / "swing.tmp").replace(DEST / "swing.csv")
            print(name, len(rows), result.iloc[0].to_dict(), flush=True)


if __name__ == "__main__":
    main()

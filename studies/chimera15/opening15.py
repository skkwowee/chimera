"""Train change specialists only on continuing windows with all ten players active."""

import numpy as np
import pandas as pd
import torch
from ablate15 import transform
from compare15 import data
from sequence15 import EPOCHS, train
from swing15 import DEST, partition, round_weights, score, weights

SEEDS = (315, 415, 515)
MODES = ("ordinary", "relative", "xyz")
WEIGHTS = ("round", "uniform", "stage")


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    frame, truth, base, valid = data()
    pd.testing.assert_frame_equal(frame, d.loc[frame.index, frame.columns], check_dtype=False)
    np.testing.assert_array_equal(truth, (y[frame.index] != 1).astype(int))
    ten = (h[:, -1, :, 5] > 0).all(1)
    use = ten[frame.index]
    assert use.sum() == 4734
    inputs = no_map(d, h, r, "cuda")
    t = torch.tensor(y != 1, device="cuda", dtype=torch.float32)
    general = np.load(DEST / "rep-17-1-1.npy")[:, EPOCHS.index(12)].mean(0)
    ref = (base + general[valid]) / 2
    w = weights(frame)[use]
    w = w / w.sum()
    rows = []
    for mode in MODES:
        current = inputs if mode == "ordinary" else transform(inputs, mode)
        for method in WEIGHTS:
            name = f"opening-{mode}-{method}"
            pred = np.broadcast_to(general, (len(SEEDS), len(EPOCHS), len(valid))).copy()
            covered = np.zeros(len(valid), int)
            for fold in range(8):
                tr, te = partition(d, fold)
                tr = tr[(y[tr] < 3) & ten[tr]]
                te = te[ten[te]]
                assert len(tr) > 0 and len(te) > 0
                covered[te] += 1
                values = {
                    "round": round_weights(d)[tr],
                    "uniform": np.ones(len(tr)),
                    "stage": round_weights(d.iloc[tr]),
                }[method]
                wt = torch.zeros(len(d), device="cuda")
                wt[torch.tensor(tr, device="cuda")] = torch.tensor(
                    values / values.mean(), device="cuda", dtype=torch.float32
                )
                for i, seed in enumerate(SEEDS):
                    pred[i][:, te] = train(current, t, wt, tr, te, 17, True, seed)
                print(name, fold, flush=True)
            np.testing.assert_array_equal(covered, ten[: len(valid)])
            assert np.isfinite(pred).all()
            np.save(DEST / f"{name}.npy", pred)
            for epoch, q in zip(EPOCHS, pred.mean(0)[:, valid], strict=True):
                p = (base + q) / 2
                np.testing.assert_allclose(p[~use], ref[~use])
                rows.append(
                    dict(recipe=name, epoch=epoch, ten_brier=w @ (p[use] - truth[use]) ** 2, **score(frame, truth, p))
                )
            pd.DataFrame(rows).to_csv(DEST / "opening.tmp", index=False)
            (DEST / "opening.tmp").replace(DEST / "opening.csv")


if __name__ == "__main__":
    main()

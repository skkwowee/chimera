"""Predict round termination independently of the other five-second outcomes."""

import numpy as np
import pandas as pd
import torch
from normalize15 import prepare
from sequence15 import EPOCHS, train
from sides15 import metrics
from swing15 import DEST, load_forecasts, partition, round_weights


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    t = torch.tensor(y >= 3, device="cuda", dtype=torch.float32)
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    truth = (labels >= 3).astype(int)
    base = models["candidate"]["endpoint"][:, 3:].sum(1)
    rows = [dict(recipe="pool18", epoch=0, share=0, **metrics(dev, truth, base))]
    for frames in [1, 17]:
        for mode in ["raw", "all", "log"]:
            name = f"end-{frames}-{mode}"
            pred = np.full((3, len(EPOCHS), len(dev)), np.nan)
            for fold in range(8):
                tr, te = partition(d, fold)
                current = inputs if mode == "raw" else prepare(inputs, tr, mode)
                for i, seed in enumerate((315, 415, 515)):
                    pred[i][:, te] = train(current, t, w, tr, te, frames, True, seed)
                print(name, fold, flush=True)
            assert np.isfinite(pred).all()
            np.save(DEST / f"{name}.npy", pred)
            for epoch, q in zip(EPOCHS, pred.mean(0), strict=True):
                for share in [0.25, 0.5, 1]:
                    rows.append(
                        dict(
                            recipe=name, epoch=epoch, share=share, **metrics(dev, truth, share * q + (1 - share) * base)
                        )
                    )
            pd.DataFrame(rows).to_csv(DEST / "ending.tmp", index=False)
            (DEST / "ending.tmp").replace(DEST / "ending.csv")


if __name__ == "__main__":
    main()

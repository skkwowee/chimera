"""Direct binary models for direction given change and round win."""

import numpy as np
import pandas as pd
import torch
from ablate15 import transform
from sequence15 import EPOCHS, train
from swing15 import DEST, load_forecasts, partition, round_weights, weights

SEEDS = (315, 415, 515)
GRID = [(1, "ordinary"), (17, "ordinary"), (1, "relative"), (17, "xyz"), (17, "relative")]


def metrics(frame, y, p):
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    w = weights(frame)
    z = p.clip(1e-12, 1 - 1e-12)
    return dict(
        brier=w @ (p - y) ** 2,
        accuracy=w @ ((p > 0.5) == y),
        logloss=-w @ (y * np.log(z) + (1 - y) * np.log1p(-z)),
        bias=w @ (p - y),
    )


def main(
    grid=GRID,
    prefix="",
    factories=None,
    seeds=SEEDS,
    checkpoints=EPOCHS,
    prepare=None,
    rates=None,
    tasks=("direction", "win"),
):
    from coordinate14 import no_map
    from features14 import development
    from search14 import target

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, models = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    rows = []
    for task in tasks:
        truth = target(d, y, task)
        idx = np.flatnonzero(truth[: len(dev)] >= 0)
        frame = dev.iloc[idx]
        base = models["candidate"][task][idx, 1].astype(float)
        rows.append(dict(task=task, recipe="pool18", epoch=0, share=0, **metrics(frame, truth[idx], base)))
        t = torch.tensor(truth, device="cuda", dtype=torch.float32)
        for frames, kind in grid:
            current = inputs if kind == "ordinary" or factories is not None else transform(inputs, kind)
            name = f"{prefix}{task}-{frames}-{kind}"
            kwargs = {} if factories is None else dict(factory=factories[kind])
            if rates is not None:
                kwargs["learning_rate"] = rates[kind]
            pred = np.full((len(seeds), len(checkpoints), len(dev)), np.nan)
            for fold in range(8):
                tr, te = partition(d, fold)
                tr = tr[truth[tr] >= 0]
                fitted = current if prepare is None else prepare(current, tr, kind)
                w = torch.zeros(len(d), device="cuda")
                wt = round_weights(d.iloc[tr])
                w[torch.tensor(tr, device="cuda")] = torch.tensor(wt / wt.mean(), device="cuda", dtype=torch.float32)
                for i, seed in enumerate(seeds):
                    pred[i][:, te] = train(fitted, t, w, tr, te, frames, True, seed, checkpoints=checkpoints, **kwargs)
                print(name, fold, flush=True)
            assert np.isfinite(pred).all()
            np.save(DEST / f"{name}.npy", pred)
            for epoch, p in zip(checkpoints, pred.mean(0)[:, idx], strict=True):
                for share in [0.25, 0.5, 1]:
                    rows.append(
                        dict(
                            task=task,
                            recipe=name,
                            epoch=epoch,
                            share=share,
                            **metrics(frame, truth[idx], share * p + (1 - share) * base),
                        )
                    )
            table = pd.DataFrame(rows)
            table.to_csv(DEST / f"{prefix}sides.tmp", index=False)
            (DEST / f"{prefix}sides.tmp").replace(DEST / f"{prefix}sides.csv")
            print(table[table.task == task].sort_values("brier").head(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

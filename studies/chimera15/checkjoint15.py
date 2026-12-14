"""Compare auxiliary training against matched change-only and pool18 forecasts."""

import numpy as np
import pandas as pd
import torch
from compare15 import data, evaluate
from joint15 import GRID, loss
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def masks():
    for coeff in GRID.values():
        z = torch.zeros(5, 8, requires_grad=True)
        loss(z, torch.arange(5), torch.ones(5), torch.ones(5), coeff).backward()
        assert not z.grad[3:, 0].any() and not z.grad[[1, 3, 4], 1].any()
        assert z.grad[:, 0].count_nonzero() == 3
        assert z.grad[:, 1].count_nonzero() == (2 if coeff[0] else 0)
        assert z.grad[:, 2].count_nonzero() == (5 if coeff[1] else 0)
        assert z.grad[:, 3:].count_nonzero() == (25 if coeff[2] else 0)


def main():
    from report14 import report

    masks()
    dev, labels, original = load_forecasts()
    frame, y, base, valid = data()
    control = original["candidate"]
    reference = pd.read_csv(DEST / "joint.csv").set_index(["recipe", "epoch"])
    assert len(reference) == 36 and reference.index.is_unique and np.isfinite(reference.to_numpy()).all()
    changes = {"pool18": base}
    rows = []
    for name, coeff in GRID.items():
        a = np.load(DEST / f"joint-{name}.npy")
        assert a.shape == (3, len(EPOCHS), len(dev), 8) and np.isfinite(a).all()
        q = a[:, EPOCHS.index(12)].astype(float).mean(0)
        changes[name] = (base + q[valid, 0]) / 2
        heads = {}
        for k, task in enumerate(["direction", "win", "endpoint"]):
            if coeff[k] > 0:
                heads[task] = q[:, 3:] if task == "endpoint" else np.column_stack([1 - q[:, k + 1], q[:, k + 1]])
        if not heads:
            continue
        mixed = {**control, **{t: (control[t] + p) / 2 for t, p in heads.items()}}
        table = report(dev, labels, control, mixed)["summary"]
        rows.append(table[table.task.isin(heads)].assign(recipe=name))
    result = evaluate(frame, y, changes["only"], changes)
    for row in result.iloc[1:].itertuples():
        np.testing.assert_allclose(row.brier, reference.loc[(row.recipe, 12), "brier"])
    summary = pd.concat(rows, ignore_index=True).drop(columns="recommend")
    assert len(summary) == 9
    summary.to_csv(DEST / "heads.csv", index=False)
    result.to_csv(DEST / "auxiliary.csv", index=False)
    print(result[["recipe", "brier", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    print(summary[["recipe", "task", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

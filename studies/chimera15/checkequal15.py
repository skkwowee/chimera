"""Compare the finer stable label, coarse task, and downstream mixture by series."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from equal15 import MODES
from integrate15 import summary
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def load(prefix, mode):
    a = np.load(DEST / f"{prefix}-{mode}-{mode}.npy")
    none = np.load(DEST / f"{prefix}-none-{mode}.npy")
    assert a.shape == (3, 12396, 3) and none.shape == a.shape[:2]
    out = np.stack((a[:, :, 0], none, (a[:, :, 1] - none).clip(min=0), a[:, :, 2]), -1)
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-5)
    assert (out >= 0).all()
    return out


def main(repeat=True):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    states, idx = targets(frame, h, r)
    linked = idx[: len(y)] >= 0
    stable = linked & (y == 1)
    valid = y < 3
    loss = (states[: len(y), :, 1] == 0).any(1)
    assert stable.sum() == 9259 and loss[stable].sum() == 390
    truth = np.eye(4)[np.where(y == 2, 3, np.where(y == 1, 1 + loss.astype(int), 0))[linked]]
    w = weights(d[linked])
    base = construct(m["candidate"])["both"]
    blocks = {"first": {k: load("equal", k) for k in MODES}}
    if repeat:
        blocks["second"] = {k: load("repeatequal", k) for k in MODES}
        blocks["six"] = {k: np.concatenate([b[k] for b in blocks.values()]) for k in MODES}
    tables, rows, fine = [], [], []
    for block, models in blocks.items():
        sums = {k: v.mean(0) for k, v in models.items()}
        outputs = {k: update(base, v[:, :, [0, 3]].sum(2)) for k, v in models.items()}
        errors = {k: np.square(v[linked] - truth).sum(1) for k, v in sums.items()}
        for k, e in errors.items():
            diff = pd.Series(w * (errors["control"] - e)).groupby(d[linked].series.to_numpy()).sum() * 16
            assert len(diff) == 16
            lo, hi = np.quantile(
                np.random.default_rng(1515).choice(diff.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975]
            )
            fine.append(
                dict(
                    block=block, recipe=k, brier=w @ e, gain=diff.mean(), lower=lo, upper=hi, improved=(diff > 0).sum()
                )
            )
            if k != "control":
                rows.append(
                    summary(d, y, {**m["candidate"], "endpoint": outputs["control"]}, outputs[k]).assign(
                        block=block, recipe=k
                    )
                )
        for task, mask, target, probs in [
            ("conditional", stable, loss, {k: v[:, 2] / v[:, 1:3].sum(1).clip(min=1e-12) for k, v in sums.items()}),
            ("any", linked, loss, {k: 1 - v[:, 1] for k, v in sums.items()}),
            ("change", valid, y != 1, {k: v[:, 0] + v[:, 3] for k, v in sums.items()}),
            ("blend", valid, y != 1, {k: change(v) for k, v in outputs.items()}),
        ]:
            table = contrasts(d[mask], target[mask].astype(int), {k: p[mask] for k, p in probs.items()})
            tables.append(table.assign(block=block, task=task))
    for key, table in [("binary", pd.concat(tables)), ("endpoint", pd.concat(rows)), ("fine", pd.DataFrame(fine))]:
        table.to_csv(DEST / f"equal_{key}.csv", index=False)
        print(
            table.filter(items=["block", "task", "recipe", "brier", "candidate", "gain", "lower", "upper", "improved"])
            .tail(12)
            .round(6)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()

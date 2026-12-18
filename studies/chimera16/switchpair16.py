"""Separate repeated teammate sight from multiple witnesses at fixed sight counts."""

import numpy as np
import pandas as pd
import torch
from fallpair16 import I, J, fit, labels, pair_inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights


def history(h):
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    live = h[:, -1, :, 5] > 0
    counts = []
    actual = []
    control = []
    for i, j in zip(I, J, strict=True):
        idx = i // 5 * 5 + (i + np.arange(1, 5)) % 5
        active = live[:, idx]
        z = seen[:, :, idx, j]
        past = z & active[:, None]
        count = past.sum(2)
        dead = (z & ~active[:, None]).sum(2)
        personal = seen[:, :, i, j]
        counts.append(np.column_stack([count, dead, personal[:, :-1]]))
        # Shift every other frame within surviving teammates, preserving time and total.
        pos = np.broadcast_to(np.arange(4), active.shape)
        alt = pos.copy()
        for s in (3, 2, 1):
            alt = np.where(active & np.roll(active, -s, axis=1), (pos + s) % 4, alt)
        rotated = past.copy()
        rotated[:, 1::2] = np.take_along_axis(past[:, 1::2], alt[:, None], 2)
        np.testing.assert_array_equal(rotated.sum(2), count)
        for view, cols in ((past, actual), (rotated, control)):
            block = []
            for length in (3, 9):
                a = view[:, -length:]
                both = (count[:, -length:-1] == 1) & (count[:, 1 - length :] == 1)
                switched = both & ~(a[:, 1:] & a[:, :-1]).any(2)
                distinct = a.any(1).sum(1)
                block.extend([distinct, distinct >= 2, switched.any(1), switched.sum(1)])
            cols.append(np.column_stack(block))

    def stack(v):
        return np.stack(v, 1).astype("f")

    return stack(counts), stack(actual), stack(control)


def evaluate(inputs, output, reference):
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    valid, common, rich, _ = pair_inputs(d, h)
    z = np.dstack([common, rich]).astype("f")
    del common, rich
    count, variants = inputs(h)
    reverse = J * 5 + I % 5

    def both(v):
        return np.dstack([v, v[:, reverse]])

    target = labels(valid)
    mask = torch.as_tensor(valid, device="cuda")
    lab = torch.as_tensor(target.argmax(1), device="cuda")
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        pred = data["pred"]
        mass = data["joint"].sum((2, 3)).reshape(n, 2, 1)
        for mode, ident in [("original", None), (reference, None), *variants.items()]:
            if mode == "original":
                p = np.load(OUT / f"fallpair-{split}-local.npz")["actual"]
            else:
                x = torch.as_tensor(
                    np.dstack([z, both(count if ident is None else np.dstack([count, ident]))]), device="cuda"
                )
                p = np.full((n, 50), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    tr = tr[target[tr].any(1)]
                    p[te] = fit(x, mask, lab, tr.copy(), te.copy())
                p[~valid[:n]] = 0
            np.testing.assert_allclose(p.sum(1)[valid[:n].any(1)], 1, atol=1e-6)
            b = p.reshape(n, 2, 25).astype(float)
            q = (mass * b / b.sum(2, keepdims=True).clip(min=1e-30)).reshape(n, 50)
            update = ((q - data["joint"].reshape(n, 50)) * data["value"]).sum(1)
            if mode == "original":
                assert abs(update).max() < 1e-10
                update *= 0
            forecast = np.clip(pred + update, 0, 1)
            loss = -np.log(p[target[:n]])
            if mode == reference:
                ref = loss
                count_pred = forecast
            rows.append(
                dict(
                    split=split,
                    mode=mode,
                    pair_nll=loss.mean(),
                    pair_gain_vs_counts=(ref - loss).mean() if ident is not None else np.nan,
                    round_gain_vs_counts=w @ ((count_pred - y) ** 2 - (forecast - y) ** 2)
                    if ident is not None
                    else np.nan,
                    **score(forecast, y, w),
                    **interval(dev, w, (pred - y) ** 2 - (forecast - y) ** 2),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).rename(columns=lambda c: c.replace("vs_counts", "vs_" + reference)).to_csv(
        OUT / output, index=False
    )


def witnesses(h):
    count, actual, control = history(h)
    return count, dict(distinct=actual, shift=control)


if __name__ == "__main__":
    evaluate(witnesses, "switchpair.csv", "counts")

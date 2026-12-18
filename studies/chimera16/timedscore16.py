"""Integrate first-loss timing and trade response without conditioning forecasts on realized time."""

import numpy as np
import pandas as pd
from fallvalue16 import value_inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from pathtrade16 import C, I, truth
from sklearn.linear_model import LogisticRegression
from timedtrade16 import bins


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    valid, r, e, state, extra = value_inputs(d, h)
    a, b, label = truth(valid, valid[..., None] & (h[:, -1, C, 5] > 0))
    np.testing.assert_array_equal(a, r)
    np.testing.assert_array_equal(b, e)
    t = bins(r, e)
    yes = label[r, e, :4].sum(1)
    sign = np.where(I < 5, 1.0, -1.0)
    z = np.concatenate(
        [
            np.broadcast_to(state[:, None], (len(d), 50, state.shape[1])),
            np.dstack([extra, extra * sign[None, :, None]]),
        ],
        2,
    )
    y = d.win.to_numpy()
    rows = []
    w = weights(dev)
    a, b = r[r < n], e[r < n]
    for split in ("maps", "teams"):
        old = np.load(OUT / f"fallcredit-{split}-local.npz")
        joint = old["joint"].reshape(n, 50)
        centered = joint - old["uniform"].reshape(n, 50)
        data = np.load(OUT / f"timedtrade-{split}-local.npz")
        clock = data["clock"]
        prior = np.broadcast_to(data["prior"][:, None], clock.shape)
        original = np.load(OUT / f"pathtrade-{split}-local.npz")["forward"]
        v = np.full((n, 50, 3, 2), np.nan)
        simple = np.full((n, 50, 2), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            use = np.isin(r, tr)
            train = z[r[use], e[use]]
            test = z[te].reshape(-1, z.shape[2])
            for timed in (True, False):

                def code(time, trade, timed=timed):
                    return np.column_stack([trade, time == 0, time == 2]) if timed else np.asarray(trade)[:, None]

                xx = code(t[use], yes[use]) * sign[e[use], None]
                model = LogisticRegression(C=0.25, max_iter=400).fit(np.column_stack([train, xx]), y[r[use]])
                for j in range(3 if timed else 1):
                    for k in range(2):
                        x = code(np.full(50, j), np.full(50, k)) * sign[:, None]
                        p = model.predict_proba(np.column_stack([test, np.tile(x, (len(te), 1))]))[:, 1].reshape(-1, 50)
                        if timed:
                            v[te, :, j, k] = p
                        else:
                            simple[te, :, k] = p
        losses = {s: {} for s in ("time", "trade", "triple", "round")}
        calibration = {}
        for name in ("forward", "rotate", "state", "prior", "shared", "untimed", "incumbent"):
            if name == "incumbent":
                q = old["pred"]
            else:
                mix = prior if name == "prior" else clock
                prob = data[name] if name in ("forward", "rotate", "state") else data["forward"]
                if name in ("shared", "untimed"):
                    prob = np.broadcast_to(original[:, :, None], prob.shape)
                mass = (mix[..., None] * prob).sum(2)
                trade = prob.sum(3)
                if name == "untimed":
                    value = simple[:, :, 0] + original.sum(2) * (simple[:, :, 1] - simple[:, :, 0])
                else:
                    value = (mix * (v[..., 0] + trade * (v[..., 1] - v[..., 0]))).sum(2)
                q = np.clip(old["base"] + (centered * value).sum(1), 0, 1)
                if name in ("forward", "prior"):
                    losses["time"][name] = ((mix[a, b] - np.eye(3)[t[r < n]]) ** 2).sum(1)
                error = joint[..., None] * mass - label[:n, :, :4]
                losses["trade"][name] = error.sum((1, 2)) ** 2
                losses["triple"][name] = error.sum((1, 2)) ** 2 + (error**2).sum((1, 2))
                calibration[("trade", name)] = score((joint * mass.sum(2)).sum(1), label[:n, :, :4].sum((1, 2)), w)[
                    "ece"
                ]
            losses["round"][name] = (q - y[:n]) ** 2
            calibration[("round", name)] = score(q, y[:n], w)["ece"]
        goal = pd.read_csv(OUT / "tradeblend.csv")
        np.testing.assert_allclose(
            w @ losses["round"]["untimed"],
            goal[(goal.split == split) & (goal.change == "centered")].brier.iloc[0],
            atol=1e-9,
            rtol=0,
        )
        for task, loss in losses.items():
            frame = dev.iloc[a] if task == "time" else dev
            wt = weights(frame)
            for key, ref in loss.items():
                if key == "forward" or (task in ("trade", "triple") and key == "shared"):
                    continue
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        brier=wt @ loss["forward"],
                        reference=wt @ ref,
                        ece=calibration.get((task, "forward")),
                        **interval(frame, wt, ref - loss["forward"]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "timedscore.csv", index=False)


if __name__ == "__main__":
    main()

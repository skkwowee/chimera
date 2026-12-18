"""Decompose first-loss transfer into total, side and within-side components."""

import numpy as np
import pandas as pd
from fallpair16 import labels
from hazard16 import GROUP
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from timedtrade16 import I, J, bins


def normalize(q, axes):
    return q / q.sum(axes, keepdims=True).clip(min=1e-30)


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    live = development()[1][:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    r, e = np.where(labels(valid)[:n])
    truth = np.zeros((n, 50, 3))
    truth[r, e, bins(r, e)] = 1
    rows = []
    for split in ("maps", "teams"):
        model = dict(np.load(OUT / f"jointclock-{split}-local.npz"))
        credit = np.load(OUT / f"fallcredit-{split}-local.npz")
        old = np.load(OUT / f"order-{split}-local.npz")
        count = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        joint = credit["joint"].reshape(n, 50)
        clock = np.load(OUT / f"timedtrade-{split}-local.npz")["clock"]
        model["incumbent"] = joint[..., None] * clock
        model["flat"] = model["flat"] * clock

        def transfer(q, mode, old=old, count=count, joint=joint, credit=credit):
            side = q.reshape(n, 2, 25).sum(2)
            prior = joint.reshape(n, 2, 25).sum(2)
            event = prior.sum(1, keepdims=True)
            if mode == "pair":
                next_side = prior
            elif mode in ("all", "rate"):
                next_side = side * np.minimum(1, (1 - count[:, 7:8]) / side.sum(1, keepdims=True).clip(min=1e-30))
                if mode == "rate":
                    next_side = normalize(prior, 1) * next_side.sum(1, keepdims=True)
            else:
                next_side = normalize(side, 1) * event
            mix = count.copy()
            mix[:, GROUP] = normalize(count[:, GROUP], 2) * next_side[:, ::-1, None]
            mix[:, 0] = 1 - count[:, 7] - next_side.sum(1)
            np.testing.assert_allclose(mix.sum(1), 1, atol=1e-9)
            assert mix.min() > -1e-8
            base = np.clip(old["base"] + ((mix - old["geometry"]) * old["values"]).sum(1), 0, 1)
            p = normalize((joint if mode in ("side", "rate") else q).reshape(n, 2, 25), 2)
            uniform = normalize(valid[:n].reshape(n, 2, 25), 2)
            delta = (p - uniform) * next_side[..., None]
            np.testing.assert_allclose(delta.sum(2), 0, atol=1e-9)
            return np.clip(base + (delta.reshape(n, 50) * credit["value"]).sum(1), 0, 1)

        for task in (
            "event",
            "timing",
            "pair",
            "joint",
            "round_pair",
            "round_side",
            "round_both",
            "round_rate",
            "round_all",
        ):
            loss = {}
            forecasts = {}
            for key, p in model.items():
                if task.startswith("round"):
                    z = transfer(p.sum(2), task.split("_")[1])
                    if key == "incumbent":
                        np.testing.assert_allclose(z, credit["pred"], atol=1e-9, rtol=0)
                    forecasts[key] = z
                    loss[key] = (z - y) ** 2
                else:
                    diff = (
                        (p - truth)
                        .sum({"event": (1, 2), "timing": (1,), "pair": (2,), "joint": ()}[task])
                        .reshape(n, -1)
                    )
                    loss[key] = diff.sum(1) ** 2 + ((diff**2).sum(1) if task != "event" else 0)
            for key in ("incumbent", "speed", "reverse", "flat"):
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        brier=w @ loss["grid"],
                        reference=w @ loss[key],
                        ece=score(forecasts["grid"], y, w)["ece"] if forecasts else np.nan,
                        **interval(dev, w, loss[key] - loss["grid"]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[(table.split == "maps") & table.control.isin(["incumbent", "flat"])].to_string(index=False))
    table.to_csv(OUT / "jointscore.csv", index=False)


if __name__ == "__main__":
    main()

"""Frozen decomposition of motion hazard substitution after HP adjustment.

Raw sensitivity is the derivative of T win probability with respect to
total loss probability before the two clipping stages. Report clipping
separately. Brier gain splits into alignment minus squared shift.
"""

import numpy as np
import pandas as pd
from escapescore16 import GROUP, health, parts
from history16 import OUT, development, load_forecasts
from order16 import sequence, weights
from routescore16 import forecast


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    h = development()[1][:n, -1]
    live = (h[..., 5] > 0).reshape(n, 2, 5).sum(2)
    balance = np.sign(live[:, 0] - live[:, 1])
    plant = h[:, 0, 13] > 0
    truth = np.eye(8)[sequence()[:n]]
    reference = pd.read_csv(OUT / "escapescore.csv")
    rows = []
    for split in ("teams", "maps"):
        hp = health(split)
        motion = parts(hp, np.load(OUT / f"tempo-{split}-local.npz")["motion"])["hazard"]
        q = dict(hp=hp, motion=motion)
        p, _ = forecast(split, q, np.arange(n), truth)
        ready = q["counts"]
        shift = hp[:, 0] - motion[:, 0]
        delta = p["motion"] - p["hp"]
        grad = np.zeros_like(hp)
        grad[:, 1:7] = hp[:, 1:7] / hp[:, 1:7].sum(1, keepdims=True)
        grad[:, 0] = -1
        np.testing.assert_allclose(motion - hp, shift[:, None] * grad, atol=1e-10)
        value = np.load(OUT / f"order-{split}-local.npz")["values"]
        z = np.load(OUT / f"fallcredit-{split}-local.npz")
        credit = ((z["joint"] - z["uniform"]) * z["value"].reshape(n, 2, 5, 5)).sum((2, 3))
        credit /= ready[:, GROUP].sum(2)[:, ::-1].clip(min=1e-30)
        order = (grad * value).sum(1)
        pair = (credit * grad[:, GROUP].sum(2)[:, ::-1]).sum(1)
        slope = order + pair
        clipping = delta - shift * slope
        gain = (p["hp"] - y) ** 2 - (p["motion"] - y) ** 2
        alignment = 2 * delta * (y - p["hp"])
        np.testing.assert_allclose(gain, alignment - delta**2, atol=1e-12)
        death = (hp[:, 0] - truth[:, 0]) ** 2 - (motion[:, 0] - truth[:, 0]) ** 2
        for task, g in [("winner", gain), ("any_death", death)]:
            expected = reference[
                (reference.split == split)
                & (reference.control == "hp")
                & (reference.model == "motion")
                & (reference.task == task)
            ]
            np.testing.assert_allclose(w @ g, expected.gain.item(), atol=1e-12)
        for stage, m in [("all", plant | ~plant), ("pre", ~plant), ("post", plant)]:
            for group, mask in [
                ("all", m),
                ("equal", m & (balance == 0)),
                ("T_more", m & (balance > 0)),
                ("CT_more", m & (balance < 0)),
            ]:
                wt = w * mask
                avg = wt / wt.sum()
                by = pd.Series(wt * gain).groupby(dev.series.to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        phase=stage,
                        balance=group,
                        windows=mask.sum(),
                        mass=wt.sum(),
                        hazard_shift=avg @ shift,
                        abs_hazard=avg @ abs(shift),
                        hazard_gain=avg @ death,
                        order_slope=avg @ order,
                        pair_slope=avg @ pair,
                        slope=avg @ slope,
                        abs_slope=avg @ abs(slope),
                        order_change=avg @ (shift * order),
                        pair_change=avg @ (shift * pair),
                        clip_change=avg @ clipping,
                        abs_clip=avg @ abs(clipping),
                        win_shift=avg @ delta,
                        abs_win=avg @ abs(delta),
                        alignment=avg @ alignment,
                        penalty=avg @ (delta**2),
                        win_gain=avg @ gain,
                        contribution=wt @ gain,
                        positive=(by > 0).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hazardslope.csv", index=False)
    print(
        out[
            [
                "split",
                "phase",
                "balance",
                "windows",
                "abs_hazard",
                "hazard_gain",
                "slope",
                "abs_slope",
                "abs_win",
                "alignment",
                "penalty",
                "win_gain",
                "contribution",
                "positive",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

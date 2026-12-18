"""Decompose zonepush position vs base Brier changes on development predictions.

Positive gains improve squared error. Contributions retain each task's published
weights. Exposure phase is preplant carrier access, outcome phase is labels only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from plantvalue16 import future_plant


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    ref = pd.read_csv(OUT / "zonepush.csv")
    now = np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1)
    later = future_plant(d).astype(bool)
    pos = np.load(OUT / "priorzone-local.npz")
    ix = np.flatnonzero(pos["source"][:n] > 0)
    assert not h[ix, -1, 0, 13].any()
    y = d.win.to_numpy()[ix]
    plant = (now | later)[ix]
    live = h[ix, -1, :, 5] > 0
    margin = live[:, :5].sum(1) - live[:, 5:].sum(1)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1].astype(bool)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    ids = np.arange(len(ix))
    dist = pos["dist"][ix, -1, :, 0]
    carrier = dist[ids, c]
    close = live & (dist < 650)
    peer = close[:, :5].sum(1) - close[ids, c]
    defenders = close[:, 5:].sum(1)
    wp = weights(dev.iloc[ix])
    w = weights(dev)[ix]
    rows = []
    for split in ["maps", "teams"]:
        z = np.load(OUT / f"zonepush-{split}-local.npz")
        np.testing.assert_array_equal(z["ix"], ix)
        base = z["base"][ix]
        shift = z["position"][ix] - base
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"][ix]
        effect = z["effect"][ix]
        updated = inc.copy()
        updated[:] = np.clip(inc + shift * effect, 0, 1)
        delta = updated - inc
        residual = y - inc
        pg = (plant - base) ** 2 - (plant - base - shift) ** 2
        wg = residual**2 - (y - updated) ** 2
        for task, gain in [("win", w @ wg), ("plant", wp @ pg)]:
            check = ref[
                (ref.split == split) & (ref.task == task) & (ref["mode"] == "position") & (ref.control == "base")
            ]
            np.testing.assert_allclose(gain, check.gain.item(), atol=1e-9)
        groups = dict(
            all=np.full(len(ix), "eligible"),
            elapsed_seconds=pd.cut(
                d.seconds.to_numpy()[ix], [-1, 40, 80, 100, np.inf], labels=["0_40", "41_80", "81_100", "over100"]
            ),
            balance=np.select([margin < 0, margin > 0], ["behind", "ahead"], default="equal"),
            live_total=live.sum(1),
            sign=np.where(delta > 0, "up", np.where(delta < 0, "down", "unchanged")),
            correction=pd.cut(
                delta, [-np.inf, -0.05, -0.01, 0.01, 0.05, np.inf], labels=["down5", "down1_5", "small", "up1_5", "up5"]
            ),
            phase=np.select(
                [zone[ids, c], zone[:, :5].any(1), zone[:, 5:].any(1)],
                ["carrier_inside", "other_T_inside", "CT_only"],
                default="unflagged",
            ),
            route=np.select(
                [carrier <= 350, carrier <= 650, carrier <= 1200], ["0_350", "351_650", "651_1200"], default="over1200"
            ),
            access=np.select(
                [carrier > 650, (peer > 0) & (defenders > 0), defenders > 0, peer > 0],
                ["far", "contested_support", "contested_alone", "open_support"],
                default="open_alone",
            ),
            outcome_only=np.select([now[ix], later[ix]], ["plant_5", "plant_5_10"], default="no_plant_10"),
        )
        groups["phase_sign"] = np.char.add(np.char.add(groups["phase"], "_"), groups["sign"])
        for axis, values in groups.items():
            for label in np.unique(values):
                m = values == label
                v = w[m] / w[m].sum()
                rows.append(
                    dict(
                        split=split,
                        axis=axis,
                        stratum=label,
                        windows=m.sum(),
                        series=dev.series.iloc[ix[m]].nunique(),
                        plants=plant[m].sum(),
                        wins=y[m].sum(),
                        plant_delta=v @ shift[m],
                        plant_residual=v @ (plant - base)[m],
                        effect=v @ effect[m],
                        incumbent=v @ inc[m],
                        win_residual=v @ residual[m],
                        correction=v @ delta[m],
                        alignment=2 * v @ (delta[m] * residual[m]),
                        penalty=v @ (delta[m] ** 2),
                        win_gain=v @ wg[m],
                        win_contribution=w[m] @ wg[m],
                        plant_contribution=wp[m] @ pg[m],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "zonegap.csv", index=False)
    print(
        table[
            ~table.axis.isin(["live_total", "route"])
            & ((table.split == "maps") | table.axis.isin(["all", "sign", "correction"]))
        ][
            [
                "split",
                "axis",
                "stratum",
                "windows",
                "win_residual",
                "correction",
                "alignment",
                "penalty",
                "win_contribution",
                "plant_contribution",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Robustness of frozen position_and_cues winner predictions in development.

Even odds is candidate T probability .40-.60. Comparable resources:
equal live counts, team HP totals within 50 and living equipment totals
within 1000. No recent contact is no cached opposing contact in four
half-second bins. Clean additionally excludes global firearm discharge,
sampled opposing potential sight and HP loss in those two seconds.
Weight within subgroup using original relative weights unless stated.
Top omissions use outcomes retrospectively, never to change forecasts.
Fixed-prediction series intervals omit development selection uncertainty.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import DEST, OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    h = development()[1][: len(d)]
    y = d.win.to_numpy()
    w = weights(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = pd.factorize(d.series, sort=True)[0]
    draws = np.random.default_rng(1515).integers(0, 16, (20000, 16))
    boot = np.eye(16)[draws].sum(1)
    live = h[:, -1, :, 5] > 0
    size = live.reshape(-1, 2, 5).sum(2)
    equal = size[:, 0] == size[:, 1]

    def gap(channel):
        totals = (h[:, -1, :, channel] * live).reshape(-1, 2, 5).sum(2)
        return abs(totals[:, 0] - totals[:, 1])

    similar = equal & (gap(5) <= 50) & (gap(7) <= 1000)
    pre = h[:, -1, 0, 13] == 0
    side = np.arange(10) // 5
    rival = side[:, None] != side
    no_contact = ~(np.load(DEST / "contact_local.npy", mmap_mode="r")[: len(d), -4:].any(1) & rival).any((1, 2))
    no_fire = ~np.load(OUT / "fireclock-local.npz")["counts"][: len(d)].any((1, 2))
    no_sight = ~(np.load(OUT / "pastview-local.npz")["possible"][: len(d), -5:].any(1) & rival).any((1, 2))
    clean = no_contact & no_fire & no_sight & ~(h[:, -5, :, 5] > h[:, -1, :, 5]).any(1)
    sec = d.seconds.to_numpy()
    ref = pd.read_csv(OUT / "gapallocmix.csv").query("base=='candidate' and model=='position_and_cues'")
    rows = []
    for split in ("teams", "maps"):
        p = references(split, y, w)["candidate"]
        even = abs(p - 0.5) <= 0.1
        z = np.load(OUT / f"gapconmix-{split}-all-local.npz")
        shift = np.zeros(len(d))
        shift[z["r"]] = logit(z["net_angles"]) - logit(z["net_balanced"])
        opening = expit(logit(p) + shift)
        pos = np.load(OUT / f"gapallocparts-{split}-uniform-local.npz")
        update = expit(logit(p) + (shift + 0.08 * pos["position"] + 0.08 * pos["cues"]))
        line = ref[ref.split == split].iloc[0]
        cost = (update - y) ** 2
        np.testing.assert_allclose(w @ cost, line.brier)
        for ctrl, q in dict(candidate=p, opening=opening).items():
            gain = (q - y) ** 2 - cost
            np.testing.assert_allclose(w @ gain, line.gain if ctrl == "candidate" else line.vs_opening)
            all_rows = sec >= 0
            groups = dict(
                all=all_rows,
                even=even,
                equal=equal,
                similar=similar,
                similar_even=similar & even,
                preplant=pre,
                postplant=~pre,
                no_contact=no_contact,
                contact=~no_contact,
                clean=clean,
                clean_similar_pre=clean & similar & pre,
                full=(size == 5).all(1),
                initial=sec < 20,
                early=(sec >= 20) & (sec < 40),
                mid=(sec >= 40) & (sec < 60),
                late=(sec >= 60) & (sec < 90),
                end=sec >= 90,
                projected=np.isin(np.arange(len(d)), z["r"]),
            )
            groups["outside"] = ~groups["projected"]
            for unit, ids, levels in [
                ("round", rd, [1, 5, 10, 20]),
                ("series", series, [1, 2]),
                ("map", pd.factorize(d["map"])[0], [1]),
            ]:
                value = np.bincount(ids, weights=w * gain)
                for n in levels:
                    groups[f"drop_best_{unit}_{n}"] = ~np.isin(ids, np.argsort(value)[-n:])
                    groups[f"drop_abs_{unit}_{n}"] = ~np.isin(ids, np.argsort(abs(value))[-n:])
            groups.update(equal_rounds=all_rows, equal_windows=all_rows)
            for label, m in groups.items():
                if not m.any():
                    continue
                g = series[m]
                ww = w[m]
                if label == "equal_rounds":
                    ww = 1 / np.bincount(rd)[rd] / len(np.unique(rd))
                if label == "equal_windows":
                    ww = np.full(len(w), 1 / len(w))
                num = np.bincount(g, weights=ww * gain[m], minlength=16)
                mass = boot @ np.bincount(g, weights=ww, minlength=16)
                valid = mass > 0
                lo, hi = np.quantile((boot @ num)[valid] / mass[valid], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        control=ctrl,
                        group=label,
                        windows=m.sum(),
                        rounds=np.unique(rd[m]).size,
                        series=np.unique(g).size,
                        weight=ww.sum(),
                        brier=ww @ cost[m] / ww.sum(),
                        gain=num.sum() / ww.sum(),
                        low=lo,
                        high=hi,
                        contribution=num.sum(),
                        positive=(num > 0).sum(),
                        abs_shift=ww @ abs(update[m] - q[m]) / ww.sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapallocaudit.csv", index=False)
    print(
        out.query("split=='maps' or group in ['all','similar','no_contact','drop_best_round_10','drop_best_series_2']")[
            ["split", "control", "group", "windows", "gain", "low", "high", "contribution"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

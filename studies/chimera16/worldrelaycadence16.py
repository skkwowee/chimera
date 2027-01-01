"""Opening kill to follow-up damage or return kill, development only. No training."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def episodes():
    root = Path("outputs/chimera12")
    d = pd.concat(
        [pd.read_csv(folder / "rows.csv", usecols=["series", "demo", "win"]) for folder in [root, root / "extra"]],
        ignore_index=True,
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    records = []
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        time.sleep(0.012)
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as z:
            assert np.isin(z["r"], ids).all()
            triggers = np.column_stack([z[k] for k in ["r", "t", "p", "w", "remaining"]])
        for row, (key, tick, k, v, left) in enumerate(triggers):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, stamp, a, b, gun, kind, hp = log[lo:hi].T
            dt = stamp - tick
            death = kind == 1
            if (death & (dt <= 0)).sum() != 1:
                continue
            assert (death & (dt == 0) & (a == k) & (b == v) & (gun == 1)).any()
            assert 0 <= k < 10 and 0 <= v < 10 and k // 5 != v // 5
            future = (dt > 0) & (dt <= 32)
            assert (dt[future] <= left).all()
            hurt = (kind == 0) & (a == k) & (gun == 1) & (hp > 0) & (b >= 0) & (b < 10) & (b // 5 == v // 5) & (b != v)
            lost = death & (b == k)
            trade = lost & (gun == 1) & (a >= 0) & (a < 10) & (a // 5 == v // 5) & (a != v)
            hit = dt[future & hurt].min(initial=999)
            killed = dt[future & lost].min(initial=999)
            lead = min(hit, killed)
            if lead == 999:
                label = "exit" if left < 32 else "quiet"
            elif hit == killed:
                label = "tie"
            elif hit < killed:
                label = "follow"
            else:
                label = "trade" if (trade & (dt == killed)).any() else "other"
            shots = np.unique(dt[(kind == 2) & (gun == 1) & (a == k) & (dt > -32) & (dt <= 0)])
            gap = shots[-1] - shots[-2] if len(shots) >= 2 else 999
            cadence = "none" if not len(shots) else "single" if len(shots) == 1 else "fast" if gap <= 7 else "slow"
            records.append(
                dict(
                    key=key,
                    series=series,
                    demo=demo,
                    row=row,
                    k=k,
                    v=v,
                    tick=tick,
                    label=label,
                    lead=lead,
                    cadence=cadence,
                    shots=len(shots),
                    gap=gap,
                    win=int(d.win.iloc[key] == (k < 5)),
                )
            )
    frame = pd.DataFrame(records)
    assert frame.key.is_unique and (frame.lead > 0).all()
    return frame


def run():
    frame = episodes()
    s = np.unique(frame.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def rate(eligible, outcome):
        def boot(x):
            return np.bincount(s, weights=x)[sample].sum(1)

        return boot(eligible & outcome) / boot(eligible)

    fast = frame.cadence == "fast"
    decisive = frame.label.isin(["follow", "trade"])
    for eligible, outcome, group in [
        (frame.shots >= 1, decisive, fast),
        (decisive, frame.label == "follow", fast),
        (decisive, frame.win == 1, frame.label == "follow"),
    ]:
        print(
            outcome.name,
            np.quantile(rate(eligible & group, outcome) - rate(eligible & ~group, outcome), [0.025, 0.975]),
        )
    rows = []
    for name, group in [("all", frame), *frame.groupby("cadence"), *frame.groupby("label")]:
        labels = group.label.value_counts()
        rows.append(
            dict(
                scope=name,
                n=len(group),
                **{key: labels.get(key, 0) for key in ["follow", "trade", "quiet", "exit", "tie", "other"]},
                wins=group.win.sum(),
                lead16=(group.lead.between(16, 32) & group.label.isin(["follow", "trade"])).sum(),
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaycadence16_counts.csv", index=False)


if __name__ == "__main__":
    run()

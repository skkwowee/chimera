"""Development movement before/after CT latest matched shot, ages 32..63.
Choose the living T with smallest 3D aim error just before the shot, not
a known target. Compare a different T matched on prior range and movement.
Both are chosen before checking survival. Movement toward the fixed shot
origin is positive. Equal nominal 24-tick intervals entirely before and
after the shot, 8 Hz samples, occasional one-tick hold in poseprior.
Smoke is a ray proxy. Last-shot sampling and survival select observations.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    cache = np.load(OUT / "lane-local.npz")
    r, j, lag = [cache[k].astype(int) for k in ("r", "j", "lag")]
    keep = (r < len(dev)) & (j >= 5) & (lag >= 32) & (lag <= 63)
    r, j, lag = r[keep], j[keep], lag[keep]
    start = cache["start"][keep]
    aim = cache["aim"][keep].astype(float)
    aim /= np.linalg.norm(aim, axis=1, keepdims=True).clip(min=1e-6)
    smoke = cache["smoke"][keep].astype(bool)
    inside = cache["inside"][keep].astype(bool)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    pre = 15 - lag // 8
    post = 17 - (lag + 7) // 8
    assert ((16 - pre) * 8 > lag).all() and ((16 - post) * 8 < lag).all() and (post + 3 <= 16).all()
    index = np.stack([pre - 3, pre, post, post + 3], axis=1)
    x = pose[r[:, None], index, :5]
    live = x[:, 1, :, 5] > 0
    delta = x[:, 1, :, :3].astype(float) - start[:, None, :]
    delta[:, :, 2] += 45
    distance = np.linalg.norm(delta, axis=2)
    cosine = (delta * aim[:, None, :]).sum(2) / distance.clip(min=1)
    angle = np.degrees(np.arccos(cosine.clip(-1, 1)))
    i = np.arange(len(r))
    primary = np.where(live, angle, np.inf).argmin(1)
    pos = x[:, :, :, :2]
    d = np.linalg.norm(pos - start[:, None, None, :2], axis=3)
    before = (d[:, 0] - d[:, 1]) * 64 / 24
    after = (d[:, 2] - d[:, 3]) * 64 / 24
    speed = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=2) * 64 / 24

    def diff(v):
        return abs(v - v[i, primary, None])

    cost = diff(distance) / 500 + diff(before) / 100 + diff(speed) / 100
    option = live & (np.arange(5) != primary[:, None])
    control = np.where(option, cost, np.inf).argmin(1)
    ok = (x[:, :, :, 5] > 0).all(1)
    pair = option.any(1)
    observed = ok[i, primary] & ok[i, control]
    tight = (diff(distance)[i, control] <= 500) & (diff(before)[i, control] <= 75) & (diff(speed)[i, control] <= 75)
    bands = dict(all=pair, smoke=smoke & ~inside, no_smoke=~smoke & ~inside, inside=inside)
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    for name, b in bands.items():
        for cohort, m in dict(
            all=pair, aligned=angle[i, primary] <= 15, early=dev.seconds.to_numpy()[r] < 40, matched=tight
        ).items():
            eligible = pair & b & m
            use = eligible & observed
            if not use.any():
                continue
            row = dict(
                ray=name,
                cohort=cohort,
                candidates=eligible.sum(),
                pairs=use.sum(),
                rounds=np.unique(rd[use]).size,
                series=dev.series.iloc[r[use]].nunique(),
            )
            for key, k in dict(aim=primary, wrong=control).items():
                a = before[i, k][use]
                z = after[i, k][use]
                row.update(
                    {
                        key + "_angle": np.median(angle[i, k][use]),
                        key + "_range": np.median(distance[i, k][use]),
                        key + "_pre": a.mean(),
                        key + "_post": z.mean(),
                        key + "_change": (z - a).mean(),
                        key + "_toward_pre": (a > 50).mean(),
                        key + "_toward_post": (z > 50).mean(),
                        key + "_retreat_pre": (a < -50).mean(),
                        key + "_retreat_post": (z < -50).mean(),
                    }
                )
            row["change_gap"] = row["aim_change"] - row["wrong_change"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "lanemove.csv", index=False)
    print(
        table[["ray", "cohort", "candidates", "pairs", "aim_pre", "aim_post", "wrong_pre", "wrong_post", "change_gap"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

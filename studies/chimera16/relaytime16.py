"""Earliest quiet ally discharge relative to each matched burst onset.
Candidates had no gunfire in -32..0 and were alive at the prior 2 Hz
sample (1..32 ticks earlier). Rank living enemies by 3D angle from shot
to prior torso position. Static sight means any of four open rays, ignoring
smoke, flash and FOV. Neither aim nor follow-up establishes target or intent.
Onsets require the round to last through the next second. Count ties once
per onset and retain nonresponders in denominators.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    shots = np.load(OUT / "burstpose-local.npy")
    r, j = np.where(shots[:, :, 0] > 0)
    z = shots[r, j]
    age = z[:, 0] - 1
    assert ((age >= 64) & (age < 96)).all()
    x = h[r, -4]
    live = x[:, :, 5] > 0
    slots = np.arange(10)
    rival = slots // 5 != j[:, None] // 5
    enemy = live & rival
    reply = np.load(OUT / "burstreply-local.npy")[r, j]
    quiet = live & ~rival & (slots != j[:, None]) & ~reply[:, :, 1:3].any(2)
    delta = x[:, :, :3] - z[:, None, 1:4]
    delta[:, :, 2] += 45 - 14 * x[:, :, 11]
    pitch, yaw = np.deg2rad(z[:, 4:6]).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    angle = np.rad2deg(
        np.arccos(((delta * aim[:, None]).sum(2) / np.linalg.norm(delta, axis=2).clip(min=1)).clip(-1, 1))
    )
    order = np.argsort(np.where(enemy, angle, np.inf), axis=1)
    clear = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -4].any(-1)
    idx = np.arange(len(j))
    first = order[:, 0]
    second = order[:, 1]
    assert enemy[idx, first].all() and live[idx, j].all()
    any_ray = (clear & enemy[:, None, :]).any(2)
    on = clear[idx, :, first]
    alt = clear[idx, :, second] & enemy[idx, second, None]
    valid = quiet.any(1)
    tight = angle[idx, first] <= 10
    delay = np.where(quiet & (reply[:, :, 0] > 0), reply[:, :, 0], 65)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    for split, g in dict(scored=r < n, extra=r >= n).items():
        for cohort, m in dict(all=valid, aligned=tight).items():
            for sample, q in dict(onset=quiet, ally=quiet).items():
                if sample == "onset":
                    take = g & m & valid
                    a = np.flatnonzero(take)
                    t = delay[a].min(1)
                    seen = (on & q).any(1)[a]
                    other = (alt & q).any(1)[a]
                    any_seen = (any_ray & q).any(1)[a]
                else:
                    a, k = np.where((g & m)[:, None] & q)
                    t = delay[a, k]
                    seen = on[a, k]
                    other = alt[a, k]
                    any_seen = any_ray[a, k]
                masks = dict(
                    all=t > 0,
                    aim=seen,
                    alternative_only=~seen & any_seen,
                    none=~any_seen,
                    aim_not_second=seen & ~other & enemy[a, second[a]],
                    second_not_aim=other & ~seen,
                )
                for key, b in masks.items():
                    if not b.any():
                        continue
                    tt = t[b]
                    hit = tt <= 64
                    rows.append(
                        dict(
                            split=split,
                            cohort=cohort,
                            unit=sample,
                            sight=key,
                            n=b.sum(),
                            onsets=len(np.unique(a[b])),
                            rounds=len(np.unique(rd[a[b]])),
                            mean_candidates=quiet[a[b]].sum(1).mean(),
                            shots=hit.sum(),
                            rate=hit.mean(),
                            through6=(tt <= 6).sum(),
                            ticks7_16=((tt > 6) & (tt <= 16)).sum(),
                            ticks17_32=((tt > 16) & (tt <= 32)).sum(),
                            ticks33_64=((tt > 32) & hit).sum(),
                            median_ticks=np.median(tt[hit]) if hit.any() else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.shots == out.through6 + out.ticks7_16 + out.ticks17_32 + out.ticks33_64).all()
    out.to_csv(OUT / "relaytime.csv", index=False)
    print(out.query("unit=='onset' and cohort=='all'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

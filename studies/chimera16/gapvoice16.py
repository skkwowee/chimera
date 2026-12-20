"""Spectator timing at first absolute directional score shift >=0.15.

Side follows the change, not necessarily the leading forecast. All rounds
retain early shots and no events. One second before the first discharge is
a descriptive speaking-time budget. Prior combat means any discharge in
ages 32..127 or any HP loss over two seconds. Current sight is estimated.
Only the latest step per source per half second is available. Interpolate
living listeners at emission against the recorded radius. Require positive
age, both endpoints alive at cutoff, no intervening-wall or masking model.
These earlier cues do not establish hearing or earlier alert availability.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def steps(h, r, events):
    age = events[..., 1] + np.arange(3, -1, -1)[None, :, None] * 32
    valid = (events[..., 0] > 0) & (age > 0)
    live = h[r, -1, :, 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    eligible = valid[:, :, :, None] & live[:, None, :, None] & live[:, None, None, :] & rival
    fraction = events[..., 1, None, None] / 32
    pos = h[r, -4:, None, :, :3] * (1 - fraction) + h[r, -5:-1, None, :, :3] * fraction
    distance = np.linalg.norm(pos - events[:, :, :, None, 3:6], axis=-1)
    reach = eligible & (distance <= events[..., 2, None])
    return np.where(reach, age[..., None], -1)


def main():
    dev = load_forecasts()[0]
    h = development()[1][: len(dev)]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    stop = round_limits(dev)
    prior = np.load(OUT / "fireclock-local.npz")["counts"]
    live = h[:, -1, :, 5] > 0
    eligible = np.flatnonzero((live.reshape(-1, 2, 5).sum(2) >= 2).all(1) & ~prior[: len(dev), -1].any(1))
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    events = np.load(OUT / "demosound-local.npz")["events"]
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gaprace-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], eligible)
            diff = z["forward"] - z["state"]
        shift = diff[:, 0] - diff[:, 1]
        high = np.flatnonzero(abs(shift) >= 0.15)
        order = high[np.argsort(dev.seconds.to_numpy()[eligible[high]], kind="stable")]
        pick = order[np.unique(rd[eligible[order]], return_index=True)[1]]
        r = eligible[pick]
        side = (shift[pick] < 0).astype(int)
        assert len(r) == np.unique(rd[r]).size
        combat = prior[r, :-1].any((1, 2)) | (h[r, -5, :, 5] > h[r, -1, :, 5]).any(1)
        seen = (sight[r, -1] & rival).any((1, 2))
        cues = steps(h, r, events[r, -4:, :, 1])
        recent = ((cues > 0) & (cues < 32)).any((1, 2, 3))
        older = (cues >= 32).any((1, 2, 3))
        favored = np.arange(10) // 5 == side[:, None]
        receives = ((cues > 0) & favored[:, None, None, :]).any((1, 2, 3))
        fired = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        assert (fired <= stop[r, None]).all() and (gun <= stop[r, None, None]).all()
        first = np.where(fired > 0, fired, 193).min(1)
        t = np.where((gun > 0) & (gun <= 192), gun, 193).reshape(len(r), 2, -1).min(2)
        hurt = t.min(1)
        good = (t[:, 0] != t[:, 1]) & (t.argmin(1) == side)
        shot = first <= 192
        hit = hurt <= 192
        for scope, m in dict(
            all=r >= 0,
            prior_combat=combat,
            current_sight=seen,
            neither=~(combat | seen),
            recent_step=recent,
            earlier_step=older,
            no_reach=~(recent | older),
            one_second=shot & (first >= 64),
        ).items():
            if not m.any():
                continue
            shotlead = first[m & shot] / 64
            hitlead = hurt[m & hit] / 64
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    eligible_rounds=np.unique(rd[eligible]).size,
                    crossings=len(high),
                    calls=m.sum(),
                    series=dev.series.iloc[r[m]].nunique(),
                    short_round=(stop[r[m]] < 192).sum(),
                    prior_combat=combat[m].sum(),
                    current_sight=seen[m].sum(),
                    recent_steps=recent[m].sum(),
                    earlier_steps=older[m].sum(),
                    favored_receives=receives[m].sum(),
                    no_shot=(~shot[m]).sum(),
                    shot_under_half=(first[m] < 32).sum(),
                    shot_half_to_one=((first[m] >= 32) & (first[m] < 64)).sum(),
                    shot_one_plus=(shot[m] & (first[m] >= 64)).sum(),
                    shot_two_plus=(shot[m] & (first[m] >= 128)).sum(),
                    shot_median_s=np.median(shotlead) if len(shotlead) else np.nan,
                    damage=hit[m].sum(),
                    damage_under_half=(hurt[m] < 32).sum(),
                    damage_one_plus=(hit[m] & (hurt[m] >= 64)).sum(),
                    damage_median_s=np.median(hitlead) if len(hitlead) else np.nan,
                    damage_before_shot=(hurt[m] < first[m]).sum(),
                    indicated_first=good[m].sum(),
                    indicated_with_one_sec=(good[m] & (first[m] >= 64) & shot[m]).sum(),
                )
            )
    out = pd.DataFrame(rows)
    assert (out.no_shot + out.shot_under_half + out.shot_half_to_one + out.shot_one_plus == out.calls).all()
    out.to_csv(OUT / "gapvoice.csv", index=False)
    print(out.query("scope in ['all','neither','one_second']").round(3).to_string(index=False))


if __name__ == "__main__":
    main()

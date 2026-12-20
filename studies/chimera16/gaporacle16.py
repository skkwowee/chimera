"""Oracle shooter diagnostic on first multi_state >=.30 development calls.

Only the evaluation knows the unique first shooter also did first damage.
Rank living enemies from cutoff pose alone. Aim uses eye to torso geometry,
without occlusion. Credit any victim at the first damage tick, with ties
reported separately. Perfect victim knowledge gives a ceiling restricted
to this strict same-shooter target, not a feasible forecasting system.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    ref = pd.read_csv(OUT / "gapidentity.csv").query("model=='multi_state' and threshold==.3")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapwarning-{split}-local.npz")
        f = d.iloc[z["r"]]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        calls = choose(rd, f.seconds.to_numpy(), z["multi_state"] >= 0.30)
        r = z["r"][calls]
        fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        shot = np.where(fire > 0, fire, 193)
        damage = np.where(gun > 0, gun, 193).min(2)
        a, b = shot.min(1), damage.min(1)
        ok = (a >= 32) & (a <= b) & (b <= 192)
        unique = ((shot == a[:, None]).sum(1) == 1) & ((damage == b[:, None]).sum(1) == 1)
        ix = np.flatnonzero(ok & unique & (shot.argmin(1) == damage.argmin(1)))
        line = ref[ref.split == split].iloc[0]
        assert (len(r), ok.sum(), len(ix)) == (line.calls, line.timely, line.same)
        shooter = shot[ix].argmin(1)
        actual = gun[ix, shooter] == b[ix, None]
        pose = h[r[ix], -1]
        enemies = (pose[:, :, 5] > 0) & (np.arange(10) // 5 != shooter[:, None] // 5)
        assert not (actual & ~enemies).any()
        n = np.arange(len(ix))
        src = pose[n, shooter]
        delta = pose[:, :, :3] - src[:, None, :3]
        dist = np.linalg.norm(delta, axis=2)
        nearest = np.where(enemies, dist, np.inf).argmin(1)
        yaw, pitch = np.deg2rad(src[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        delta[:, :, 2] += 45 - 14 * pose[:, :, 11] - (64 - 18 * src[:, None, 11])
        cosine = (delta * axis[:, None, :]).sum(2) / np.linalg.norm(delta, axis=2).clip(min=1)
        aim = np.where(enemies, cosine, -np.inf).argmax(1)
        near = actual[n, nearest]
        aligned = actual[n, aim]
        chance = actual.sum(1) / enemies.sum(1)
        for name, m in dict(
            all=ix >= 0, immediate=a[ix] == b[ix], later=a[ix] < b[ix], multiple=enemies.sum(1) > 1
        ).items():
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    calls=len(r),
                    timely=ok.sum(),
                    same=m.sum(),
                    victim_ties=(actual[m].sum(1) > 1).sum(),
                    random_expected=chance[m].sum(),
                    nearest=near[m].sum(),
                    aim=aligned[m].sum(),
                    both=(near & aligned & m).sum(),
                    oracle_either=((near | aligned) & m).sum(),
                    nearest_conditional=near[m].mean(),
                    aim_conditional=aligned[m].mean(),
                    nearest_per_call=near[m].sum() / len(r),
                    aim_per_call=aligned[m].sum() / len(r),
                    perfect_pair_per_call=m.sum() / len(r),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaporacle.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

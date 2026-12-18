"""Check the different-opponent signal under tighter fight-context matching."""

import numpy as np
import pandas as pd
from mutualmotionscore16 import main as score
from shotdodge16 import OUT, match, observations


def audit():
    g = observations()
    r, i, j = g[["row", "listener", "rival"]].to_numpy().T
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 12]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2] > 0
    visible = np.load(OUT / "pastview-local.npz")["possible"][r, -2]
    ids = np.arange(10)
    others = (ids != j[:, None]) & (ids // 5 != i[:, None] // 5) & (pos[:, :, 5] > 0)
    diff = pos[:, :, :3] - pos[np.arange(len(r)), i, None, :3]
    dist = np.linalg.norm(diff, axis=2)
    yaw = np.rad2deg(np.arctan2(diff[:, :, 1], diff[:, :, 0]))
    angle = abs((yaw - pos[:, :, 3]) % 360 - 180)
    g["alive"] = others.sum(1)
    g["close"] = (others & (dist <= 1200)).sum(1)
    g["second"] = np.where(others, dist, 9999).min(1).clip(max=2000)
    g["aligned"] = np.where(others, angle, 180).min(1)
    g["exposed"] = (visible[np.arange(len(r)), :, i] & others).any(1)
    g["alone"] = fire.sum(1) <= 1
    rows = []
    for split, f in dict(all=g, scored=g[g.scored], extra=g[~g.scored]).items():
        for mode, q in dict(adjusted=f, isolated=f[f.alone]).items():
            a, b = match(q, dict(second=300, aligned=30, alive=1), ("exposed", "close"))
            for label, z in dict(active=a, quiet=b).items():
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        arm=label,
                        n=len(z),
                        series=z.series.nunique(),
                        hits=z.different_first.sum(),
                        rate=z.different_first.mean(),
                        nearest=z.hit.mean(),
                        distance=z.second.mean(),
                        aim=z.aligned.mean(),
                        exposed=z.exposed.mean(),
                        others=z.alive.mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "dodgeother.csv", index=False)


if __name__ == "__main__":
    audit()
    score("dodgerace", ("uniform", "clock", "movement"))

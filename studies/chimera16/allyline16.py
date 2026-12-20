"""Pre-impact separation as viewed by the shooter, conditional on an injury.
Use 3D poses 1..8 ticks before impact and fixed eye/torso offsets. A wide
angle is a geometric opportunity, not a coordinated crossfire. Coarse sight
is estimated 1..32 ticks before impact. Race outcomes use +1..32 ticks.
Chain is an outcome only: same weapon fires at injury and helper damage
ticks with <=8 tick gaps. It cannot establish continuous trigger input.
Rifle is the hitreply16 assault rifle list. Multiple candidates per injury.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    e, v = r[idx], j[idx]
    data = np.load(OUT / "retaliate-local.npz")
    age, src = data["event"][e, v, :2].T
    race = data["race"][e, v, k]
    rifle = race[:, 0] > 0
    incoming = race[:, 1]
    got = incoming > 0
    chain = race[:, 4] > 0
    assert not (chain & ~got).any()
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    t = 15 - age // 8
    assert (((16 - t) * 8 > age) & ((16 - t) * 8 <= age + 8)).all()
    eye = pose[e, t, src, :3].astype(float)
    eye[:, 2] += 64

    def body(slot):
        p = pose[e, t, slot, :3].astype(float)
        p[:, 2] += 45
        return p

    victim = body(v)
    ally = body(k)
    gap = np.linalg.norm(ally - victim, axis=1)

    def unit(x):
        return x / np.linalg.norm(x, axis=1)[:, None].clip(min=1e-6)

    angle = np.degrees(np.arccos((unit(victim - eye) * unit(ally - eye)).sum(1).clip(-1, 1)))
    band = np.select([angle <= 5, angle <= 15, angle <= 30], ["0_5", "5_15", "15_30"], default="over30")
    possible = np.load(OUT / "pastview-local.npz")["possible"][e, 7 - age // 32, k, src]
    a = np.where(hit, lag, 33)
    b = np.where(got, incoming, 33)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split, g in dict(scored=e < n, extra=e >= n).items():
        for scope, m in dict(
            all=g, near=gap < 250, near500=gap < 500, possible=possible, near_quiet=(gap < 250) & (prior[:, 0] == 0)
        ).items():
            for weapon, w in dict(all=g, rifle=rifle, other=~rifle).items():
                for label, z in [
                    ("all", g),
                    ("wide15", angle > 15),
                    ("line15", angle <= 15),
                    *[(name, band == name) for name in np.unique(band)],
                ]:
                    u = g & m & w & z
                    if not u.any():
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            weapon=weapon,
                            angle=label,
                            n=u.sum(),
                            injuries=np.unique(idx[u]).size,
                            rounds=np.unique(rd[e[u]]).size,
                            median_gap=np.median(gap[u]),
                            median_range=np.median(np.linalg.norm(eye[u] - victim[u], axis=1)),
                            possible=possible[u].sum(),
                            prior_fire=(prior[u, 0] > 0).sum(),
                            helper_hit=hit[u].sum(),
                            shooter_hit=got[u].sum(),
                            contested=(hit & got & u).sum(),
                            helper_first=(a[u] < b[u]).sum(),
                            shooter_first=(b[u] < a[u]).sum(),
                            helper_rate=hit[u].mean(),
                            shooter_rate=got[u].mean(),
                            same_tick_incoming=(race[u, 3] > 0).sum(),
                            chain=chain[u].sum(),
                            rifle_chain=(chain & rifle & u).sum(),
                            nonchain=(got & ~chain & u).sum(),
                            shooter_by8=(b[u] <= 8).sum(),
                            median_incoming=np.median(b[u & got]) if (u & got).any() else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.chain + out.nonchain == out.shooter_hit).all()
    out.to_csv(OUT / "allyline.csv", index=False)
    print(
        out.query("scope in ['all','near'] and angle in ['all','line15','wide15','0_5'] and weapon=='all'")[
            [
                "split",
                "scope",
                "angle",
                "n",
                "helper_hit",
                "shooter_hit",
                "helper_first",
                "shooter_first",
                "chain",
                "rifle_chain",
                "shooter_by8",
                "median_incoming",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

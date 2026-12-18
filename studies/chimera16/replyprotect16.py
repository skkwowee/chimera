"""Paired, descriptive mixed-loadout comparisons in scored development windows.

A lone tracked rifle is an inventory proxy, not evidence of a purchase.
All slices use cutoff data except those named next_contact. One comparison
per eligible team-window, with equal weight per live nonholder within it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def main():
    root = OUT.parent / "chimera12"
    d = pd.read_csv(root / "rows.csv")
    n = len(d)
    h = np.load(root / "history.npy", mmap_mode="r")[:, -5:]
    assert len(h) == n
    live = h[..., 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -5:]
    guns = inv[..., 6:10] > 0  # AWP, AK-47, M4A1-S, M4A4
    rifle = guns.any(-1)
    assert not rifle[~live].any()
    count = live[:, -1].reshape(n, 2, 5).sum(2)
    r, side = np.where((count >= 2) & (rifle[:, -1].reshape(n, 2, 5).sum(2) == 1))
    own = np.arange(10)[None, :] // 5 == side[:, None]
    active = own & live[r, -1]
    holder = own & rifle[r, -1]
    peers = active & ~holder
    assert (holder.sum(1) == 1).all() and peers.any(1).all()

    # Require the entire roster and the side's tracked gun allocation stable.
    stable = (live[r] == live[r, -1:]).all((1, 2))
    stable &= ~((guns[r] != guns[r, -1:]) & own[:, None, :, None]).any((1, 2, 3))
    contact = np.load(OUT.parent / "chimera15/contact_local.npy", mmap_mode="r")
    quiet = stable & ~contact[r, -4:].any((1, 2, 3))
    pre = h[r, -1, 0, 13] == 0
    awp = (holder & guns[r, -1, :, 0]).any(1)
    other_low = ((h[r, -1, :, 7] < 3000) | ~peers).all(1)
    xyz = h[r, :, :, :3]
    path = np.linalg.norm(np.diff(xyz[..., :2], axis=1), axis=-1).sum(1)
    distance = np.linalg.norm(xyz[:, :, :, None] - xyz[:, :, None, :], axis=-1)
    opponents = ~own[:, None, :] & live[r]
    nearest = np.where(opponents[:, :, None, :], distance, np.inf).min(3)
    assert np.isfinite(nearest).all()
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -5:]
    exposed = (view & opponents[..., None]).any(2)

    # Future outcomes are only used as diagnostics, never as predictors.
    events = np.load(OUT / "outcomes-local.npz")
    damage = events["damage"][r]
    first = np.where(damage > 0, damage, 999).min((1, 2))
    engage = first <= 192
    first_link = (damage == first[:, None, None]) & engage[:, None, None]
    hit = ((damage > 0) & (damage <= 192)).any(1)
    fields = dict(
        path_xy_2s=path,
        exposed_any_2s=exposed.any(1),
        exposed_now=exposed[:, -1],
        nearest_enemy=nearest[:, -1],
        closed_distance_2s=nearest[:, 0] - nearest[:, -1],
        hp=h[r, -1, :, 5],
        equipment=h[r, -1, :, 7],
        takes_hit_3s=hit,
        first_hit_received=first_link.any(1),
        first_hit_dealt=first_link.any(2),
    )
    groups = dict(
        stable=stable,
        quiet=quiet,
        pre_quiet=pre & quiet,
        pre_quiet_five=pre & quiet & (count[r, side] == 5),
        pre_quiet_low_peers=pre & quiet & other_low,
        pre_quiet_awp=pre & quiet & awp,
        pre_quiet_ak_m4=pre & quiet & ~awp,
        next_contact=pre & quiet & engage,
        next_contact_low_peers=pre & quiet & engage & other_low,
    )
    rows = []
    for group, subset in groups.items():
        for team, filt in [("all", True), ("T", side == 0), ("CT", side == 1)]:
            use = subset & filt
            if not use.any():
                continue
            frame = d.iloc[r[use]]
            series = frame.series.to_numpy()
            rounds = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
            for metric, z in fields.items():
                a = (z[use] * holder[use]).sum(1)
                b = (z[use] * peers[use]).sum(1) / peers[use].sum(1)
                gap = pd.Series(a - b).groupby(series).mean()
                rows.append(
                    dict(
                        group=group,
                        team=team,
                        metric=metric,
                        team_windows=len(frame),
                        windows=frame.index.nunique(),
                        rounds=len(np.unique(rounds)),
                        round_mean=pd.Series(a - b).groupby(rounds).mean().mean(),
                        holder=a.mean(),
                        peer=b.mean(),
                        difference=(a - b).mean(),
                        series_mean=gap.mean(),
                        holder_lower=(gap < 0).sum(),
                        series=len(gap),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "replyprotect.csv", index=False)
    summary = table[(table.team == "all") & table.group.isin(["pre_quiet", "next_contact"])]
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

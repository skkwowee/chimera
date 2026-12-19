"""Development descriptive audit of territory marginal and next gun damage.

Marginal is estimated loss of centrality-weighted territory when removing
one live player. Compare simultaneous teammates with unequal marginal.
Within each activity comparison pick the closest geometric match per
team-window before examining future labels. Activity uses ticks -127..0;
shot includes any firearm discharge, step excludes shooters, quiet means
neither. Missing step coverage excluded. Future opposing firearm HP damage
in ticks 1..128 only. Pair race ignores damage by a third player; team-first
counts sole first dealer among all five, with ties excluded. No causality.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -1]
    live = x[:, :, 5] > 0
    m = np.load(OUT / "territorycheck-local.npz")["marginal"]
    shot = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    with np.load(OUT / "demosound-local.npz") as z:
        step = z["events"][:, -4:, :, 1, 0].any(1)
        available = z["available"]
    state = np.where(shot, 2, step.astype(int))
    side = np.arange(10) // 5
    enemy = (side[:, None] != side) & live[:, None, :]
    visible = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    sight = (visible & enemy).any(2)
    seen = (visible.swapaxes(1, 2) & enemy).any(2)
    delta = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3)
    near = np.where(enemy, dist, np.inf).min(2)
    r, a, b = np.where(
        available[:, None, None]
        & live[:, :, None]
        & live[:, None, :]
        & (side[:, None] == side)
        & (m[:, :, None] > m[:, None, :] + 1e-6)
    )
    hi, lo = state[r, a], state[r, b]
    dr = abs(near[r, a] - near[r, b])
    same = (sight[r, a] == sight[r, b]) & (seen[r, a] == seen[r, b])
    dh = abs(x[r, a, 5] - x[r, b, 5])
    dg = abs(x[r, a, 7] - x[r, b, 7])
    match = same & (dr <= 200)
    strict = match & (dh <= 25) & (dg <= 1500)
    team = 2 * r + side[a]
    order = np.argsort(dr / 200 + dh / 25 + dg / 1500, kind="stable")
    # Only the following arrays are future labels.
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    assert len(gun) == len(d) and gun.max() <= 192
    when = np.where((gun > 0) & (gun <= 128), gun, 129).min(2)
    first = when.reshape(len(d), 2, 5).min(2).repeat(5, axis=1)
    next_actor = (when == first) & (when < 129)
    sole = next_actor & (next_actor.reshape(len(d), 2, 5).sum(2).repeat(5, axis=1) == 1)
    assert not (sole & ~live).any()
    rows = []
    for label, mask in [
        ("all", hi >= 0),
        ("both_shot", (hi == 2) & (lo == 2)),
        ("both_step", (hi == 1) & (lo == 1)),
        ("both_quiet", (hi == 0) & (lo == 0)),
        ("high_shot_low_quiet", (hi == 2) & (lo == 0)),
        ("high_quiet_low_shot", (hi == 0) & (lo == 2)),
        ("high_step_low_quiet", (hi == 1) & (lo == 0)),
        ("high_quiet_low_step", (hi == 0) & (lo == 1)),
    ]:
        for mode, g in [("raw", mask), ("matched", mask & match), ("strict", mask & strict)]:
            candidates = order[g[order]]
            pick = candidates[np.unique(team[candidates], return_index=True)[1]]
            for split, base in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
                p = pick[base[pick]]
                if not len(p):
                    continue
                u = r[p], a[p]
                v = r[p], b[p]
                t, s = when[u], when[v]
                win = (t < s).sum()
                loss = (t > s).sum()
                rows.append(
                    dict(
                        group=label,
                        mode=mode,
                        split=split,
                        pairs=len(p),
                        windows=np.unique(r[p]).size,
                        range_gap=(near[u] - near[v]).mean(),
                        high_first=win,
                        low_first=loss,
                        tie=((t == s) & (s < 129)).sum(),
                        neither=((t == 129) & (s == 129)).sum(),
                        high_share=win / max(win + loss, 1),
                        high_team_first=sole[u].sum(),
                        low_team_first=sole[v].sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "territoryactor.csv", index=False, float_format="%.6f")
    print(
        df[(df["mode"] == "matched") | ((df["mode"] == "strict") & (df.split == "pooled"))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

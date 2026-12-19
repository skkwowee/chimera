"""Development-only future labels for territoryactor shooter vs quiet races.

Reproduce one pair per team-window per territory ordering, allowing overlap
between orderings. Quiet means no firearm discharge or step in ticks -127..0.
Past sight means potential visibility in five samples from -128 through 0.
Past hurt means damage by this actor, any weapon in -127..0. Latest gun victim
uses last recorded target on tied ticks. Fresh means neither sight nor damage
in those histories, not necessarily unknown. First-target decomposition
keeps ambiguous multi-victim ticks separate. Fresh-only re-races allow
earlier damage to a known opponent. The shared 4s check requires neither
player had sampled sight or dealt damage to a candidate within four seconds.
All labels use firearm hits +1..128.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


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
    history = np.load(OUT / "pastview-local.npz")["possible"][:, -5:].any(1)
    hurt = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    past = np.load(OUT / "spraypast-local.npy", mmap_mode="r")
    latest = (past[:, :, 0, None] > 0) & (np.arange(10) == past[:, :, 1, None])
    assert (hurt[latest]).all()
    fresh = ~(history | hurt)
    future = np.where((gun > 0) & (gun <= 128), gun, 129)
    new_time = np.where(fresh, future, 129).min(2)
    long_fresh = ~(
        np.load(OUT / "pastview-local.npz")["possible"].any(1)
        | np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -8:].any(1)
    )
    rows = []
    for label, ok in [("matched", match), ("strict", strict)]:
        selected = []
        for group in [(hi == 2) & (lo == 0), (hi == 0) & (lo == 2)]:
            c = order[(ok & group)[order]]
            selected.append(c[np.unique(team[c], return_index=True)[1]])
        p = np.concatenate(selected)
        shooter = np.where(hi[p] == 2, a[p], b[p])
        quiet = np.where(hi[p] == 2, b[p], a[p])
        obs = r[p]
        assert shot[obs, shooter].all() and not shot[obs, quiet].any()
        for scope, mask in [
            ("both_orders", obs >= 0),
            ("higher", hi[p] == 2),
            ("lower", hi[p] == 0),
            (
                "no_live_history",
                ~((history[obs, shooter] | hurt[obs, shooter]) & enemy[obs, shooter]).any(1)
                & ~((history[obs, quiet] | hurt[obs, quiet]) & enemy[obs, quiet]).any(1),
            ),
        ]:
            for split, base in [("pooled", obs >= 0), ("scored", obs < n), ("extra", obs >= n)]:
                keep = base & mask
                for role, actor, other in [("shooter", shooter, quiet), ("quiet", quiet, shooter)]:
                    u = obs[keep], actor[keep]
                    v = obs[keep], other[keep]
                    first = when[u] < when[v]
                    shared = long_fresh[u] & long_fresh[v]
                    share_win = np.where(shared, future[u], 129).min(1) < np.where(shared, future[v], 129).min(1)
                    hits = (future[u] == when[u][:, None]) & first[:, None]
                    unique = hits.sum(1) == 1
                    repeat = (hits & hurt[u]).any(1) & unique
                    last = (hits & latest[u]).any(1) & unique
                    sight_only = (hits & history[u]).any(1) & ~repeat & unique
                    unseen = (hits & fresh[u]).any(1) & unique
                    multi = hits.sum(1) > 1
                    assert np.array_equal(repeat | sight_only | unseen | multi, first)
                    rows.append(
                        dict(
                            mode=label,
                            scope=scope,
                            split=split,
                            role=role,
                            pairs=keep.sum(),
                            wins=first.sum(),
                            latest_gun=last.sum(),
                            other_hurt=(repeat & ~last).sum(),
                            sight_only=sight_only.sum(),
                            fresh=unseen.sum(),
                            multi=multi.sum(),
                            fresh_rerace=(new_time[u] < new_time[v]).sum(),
                            both_fresh_4s_rerace=share_win.sum(),
                            ties=((when[u] == when[v]) & (when[u] < 129)).sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "actorfollow.csv", index=False, float_format="%.6f")
    print(
        df[(df.scope == "both_orders") | ((df.scope == "no_live_history") & (df.split == "pooled"))].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()

"""Nested restrictions on matched development teammate races from actorfollow16.

One pair per territory ordering per team-window, overlap allowed. Shot and
step use ticks -127..0; step excludes shooters, quiet excludes both. Both
must have no sampled potential sight and no outgoing damage to eligible
opponents in prior 4s. Aim is cutoff 3D error toward a torso proxy.
Primary aim test restricts best eligible error and nearest eligible range
differences. Same-target sensitivity restricts each enemy independently.
Future labels only: opposing gun HP damage ticks +1..128. Descriptive,
no identification of hearing, roles or effect of actions.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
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
    fresh = ~(
        np.load(OUT / "pastview-local.npz")["possible"].any(1)
        | np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -8:].any(1)
    )
    angle = degrees(x)
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    future = np.where((gun > 0) & (gun <= 128), gun, 129)
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    rows = []
    for label, state_id in [("quiet", 0), ("step", 1)]:
        selected = []
        for group in [(hi == 2) & (lo == state_id), (hi == state_id) & (lo == 2)]:
            c = order[(match & group)[order]]
            selected.append(c[np.unique(team[c], return_index=True)[1]])
        p = np.concatenate(selected)
        obs = r[p]
        s = obs, np.where(hi[p] == 2, a[p], b[p])
        q = obs, np.where(hi[p] == 2, b[p], a[p])
        valid = fresh[s] & fresh[q] & enemy[s]
        assert np.array_equal(enemy[s], enemy[q])

        def best(values, valid=valid):
            return np.where(valid, values, 1e6).min(1)

        da = best(angle[s]) - best(angle[q])
        dd = best(dist[s]) - best(dist[q])
        ok = strict[p] & valid.any(1)
        same_target = valid & (abs(angle[s] - angle[q]) <= 15) & (abs(dist[s] - dist[q]) <= 200)
        loose = valid & (abs(angle[s] - angle[q]) <= 30) & (abs(dist[s] - dist[q]) <= 300)
        for mode, k, targets in [
            ("matched", match[p], valid),
            ("strict", strict[p], valid),
            ("aim30", ok & (abs(dd) <= 200) & (abs(da) <= 30), valid),
            ("aim15", ok & (abs(dd) <= 200) & (abs(da) <= 15), valid),
            ("aim10", ok & (abs(dd) <= 200) & (abs(da) <= 10), valid),
            ("ready_aim15", ok & (abs(dd) <= 200) & (abs(da) <= 15) & ready[s] & ready[q], valid),
            ("same_loose", ok & loose.any(1), loose),
            ("same_target", ok & same_target.any(1), same_target),
        ]:
            # No outcome-dependent selection. Compare first gun hits on the common set.
            left = np.where(targets, future[s], 129).min(1)
            right = np.where(targets, future[q], 129).min(1)
            for split, g in [("pooled", obs >= 0), ("scored", obs < n), ("extra", obs >= n)]:
                use = k & g
                candidates = use & targets.any(1)
                win = (use & (left < right)).sum()
                loss = (use & (left > right)).sum()
                tied = (use & (left == right) & (left <= 128)).sum()
                neither = (use & (left == 129) & (right == 129)).sum()
                assert win + loss + tied + neither == use.sum()
                rows.append(
                    dict(
                        control=label,
                        mode=mode,
                        split=split,
                        pairs=use.sum(),
                        eligible=candidates.sum(),
                        windows=np.unique(obs[use]).size,
                        shooter=win,
                        teammate=loss,
                        ties=tied,
                        neither=neither,
                        share=win / (win + loss) if win + loss else np.nan,
                        best_angle_gap=da[candidates].mean(),
                        nearest_gap=dd[candidates].mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "actoraim.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | df["mode"].isin(["aim15", "same_target"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

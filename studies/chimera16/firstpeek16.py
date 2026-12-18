"""Audit shared-exposure selection from first solo exposure after a blank frame.

A death by the next sample precludes the original pair surviving jointly.
No inference about arrival or death order inside that half second. All
eligible entries are counted, including immediate attacker and target kills.
Damage order compares all initially live attackers vs the same enemy.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    _, h, _, _ = development()
    h = h[:n, -9:]
    live = h[:, :, :, 5] > 0
    side = np.arange(10) // 5
    enemy = side[:, None] != side
    allowed = enemy & live[:, :, :, None] & live[:, :, None, :]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n].any(-1)
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -8:] > 0
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    hits = np.concatenate([prior, (damage[:, None] > 0) & (damage[:, None] <= 32)], 1)
    keys = ["series", "demo", "round", "seconds"]
    prev = dev.set_index(keys).index.get_indexer(dev.assign(seconds=dev.seconds - 5).set_index(keys).index)
    rows = []
    for mode, raw in dict(sight=view, wall=rays).items():
        seen = allowed & raw
        count = seen.sum(2)
        r, t, v = np.where((count[:, :-2] == 0) & (count[:, 1:-1] == 1))
        t += 1
        a = seen[r, t, :, v].argmax(1)
        team = live[r, t] & enemy[v]
        helpers = team & (np.arange(10) != a[:, None])
        possible = helpers.any(1)
        close = np.linalg.norm(h[r, t, :, :3] - h[r, t, a, None, :3], axis=2)
        nearby = (helpers & (close <= 750)).any(1)
        after = seen[r, t + 1, :, v]
        joint = seen[r, t + 1, a, v] & (after.sum(1) == 2)
        assert possible[joint].all()
        if mode == "sight":
            assert joint.sum() == 116
        replacement = (helpers & after).any(1)
        dead = ~live[r, t + 1, a]
        target = ~live[r, t + 1, v]
        assert not (joint & (dead | target)).any()
        fresh = ~((prior[r, t - 1, :, v] | prior[r, t - 1, v, :]) & team).any(1)
        moved = np.linalg.norm(h[r, t, a, :2] - h[r, t - 1, a, :2], axis=1) >= 20
        times = t[:, None] + np.arange(2)
        offsets = (t + 2) * 32
        valid = prev[r] >= 0
        coarse = []
        exact = []
        for src, dst in [(np.arange(10)[None, :], v[:, None]), (v[:, None], np.arange(10)[None, :])]:
            links = hits[r[:, None, None], times[:, :, None], src[:, None, :], dst[:, None, :]]
            coarse.append(np.where((links & team[:, None, :]).any(2), np.arange(2), 99).min(1))
            before = damage[prev[r, None], src, dst]
            later = damage[r[:, None], src, dst]
            valid &= ~(team & (before > 0) & (before <= offsets[:, None])).any(1)
            dt = np.where(before > 0, before, np.where(later > 0, later + 320, 999)) - offsets[:, None]
            first = np.where(team & (dt > 0) & (dt <= 64), dt, 999).min(1)
            np.testing.assert_array_equal(
                np.where(first[valid] == 999, 99, (first[valid] - 1) // 32), coarse[-1][valid]
            )
            exact.append(first)
        x, y = exact
        for scope, mask in dict(
            all=r >= 0,
            eligible=possible,
            nearby=nearby,
            clean=possible & fresh,
            moving=nearby & moved,
            clean_nearby=nearby & fresh,
            reciprocal=possible & seen[r, t, v, a],
        ).items():
            for name, flag in dict(
                all=r >= 0,
                retained=joint,
                excluded=~joint,
                peeker_died=dead,
                target_died=target,
                survived_excluded=~dead & ~target & ~joint,
                helper_sees=replacement,
                helper_excluded=replacement & ~joint,
                helper_after_death=replacement & dead,
                solo_with_helper=(after.sum(1) == 1) & replacement,
            ).items():
                use = flag & mask
                if not use.any():
                    continue
                ok = use & valid
                won = (ok & (x < y)).sum()
                lost = (ok & (y < x)).sum()
                rows.append(
                    dict(
                        mode=mode,
                        scope=scope,
                        group=name,
                        events=use.sum(),
                        windows=len(np.unique(r[use])),
                        series=dev.series.iloc[r[use]].nunique(),
                        peeker_dead=dead[use].sum(),
                        target_dead=target[use].sum(),
                        either_dead=(dead | target)[use].sum(),
                        helper_sees=replacement[use].sum(),
                        retained=joint[use].sum(),
                        early_out=(coarse[0][use] == 0).sum(),
                        early_in=(coarse[1][use] == 0).sum(),
                        exact_n=ok.sum(),
                        attacker_first=won,
                        target_first=lost,
                        tied=(ok & (x == y) & (x <= 64)).sum(),
                        no_hit=(ok & (x == 999) & (y == 999)).sum(),
                        decisive=won / (won + lost) if won + lost else np.nan,
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "firstpeek.csv", index=False)
    print(
        tab[(tab["mode"] == "sight") & tab.scope.isin(["all", "eligible", "nearby", "clean_nearby"])]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

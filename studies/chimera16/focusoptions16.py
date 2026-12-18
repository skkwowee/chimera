"""Compare aim allocation when a pair of teammates has an actual alternative sightline."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n, -9:]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:n, -5:].transpose(3, 0, 1, 2)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    rows = []
    for t in range(4, 8):
        angles = degrees(h[:, t])
        for side in (0, 1):
            team = np.arange(5) + side * 5
            opp = np.arange(5) + (1 - side) * 5
            a, b = np.triu_indices(5, 1)
            v = view[:, t, team][:, :, opp] & ready[:, t - 4, team, None]
            shared = (v[:, a] & v[:, b]).sum(2)
            union = (v[:, a] | v[:, b]).sum(2)
            r, k = np.where((shared > 0) & (union >= 2))
            i, j = team[a[k]], team[b[k]]
            candidates = v[r[:, None], np.stack([a[k], b[k]], 1)]
            err = angles[r[:, None], np.stack([i, j], 1)][:, :, opp]
            chosen = np.where(candidates, err, np.inf).argmin(2)
            same = chosen[:, 0] == chosen[:, 1]
            chance = shared[r, k] / candidates.sum(2).prod(1)
            pre = h[r, t, :, 5] > 0
            death = pre & (h[r, t + 1, :, 5] <= 0)
            for group, mask in [
                ("all", r >= 0),
                ("both_choice", candidates.sum(2).min(1) >= 2),
                ("aligned", np.where(candidates, err, np.inf).min(2).max(1) < 15),
            ]:
                for flag in (True, False):
                    m = mask & (same == flag)
                    rows.append(
                        dict(
                            group=group,
                            shared=flag,
                            pairs=m.sum(),
                            expected=chance[m].sum(),
                            damage=hit[r[m], t - 4][:, team].any((1, 2)).sum(),
                            enemy_loss=death[m][:, opp].any(1).sum(),
                            own_loss=death[m][:, team].any(1).sum(),
                        )
                    )
    out = pd.DataFrame(rows).groupby(["group", "shared"], as_index=False).sum()
    out["expected_shared_total"] = out.groupby("group")["expected"].transform("sum")
    out = out.drop(columns="expected")
    print(out.to_string(index=False))
    out.to_csv(OUT / "focusoptions.csv", index=False)


if __name__ == "__main__":
    main()

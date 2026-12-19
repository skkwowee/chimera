"""Matched coachbackup development audit using only own and friendly state.

Quiet player with nearest ally <=600 and >=2 live allies. First per player
and round for each rule. Match across rounds without replacement on map,
side, split, plant state, time, movement, gaps, HP and alive ally count.
Primary ally HP is before injury. Sensitivity uses current HP. Shared means
both have opposing HP contact in either direction with the same opponent
in future ticks +1..320. The opponent need not be the past attacker.
Outcome labels are never used for matching. No causal or advice claim.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    keep = rules["near_only"] | rules["second_only"] | rules["neither"]
    group = np.select([rules["near_only"], rules["second_only"]], ["nearest", "second"], default="neither")[keep]
    r, i, j = r[keep], i[keep], j[keep]
    slots = np.arange(10)
    xyz = h[r, -1, :, :3]
    distance = np.linalg.norm(xyz - xyz[np.arange(len(r)), i, None], axis=2)
    choices = (h[r, -1, :, 5] > 0) & (slots // 5 == i[:, None] // 5) & (slots != i[:, None]) & (slots != j[:, None])
    k = np.where(choices, distance, np.inf).argmin(1)

    def move(slot):
        return np.linalg.norm(h[r, -1, slot, :2] - h[r, -3, slot, :2], axis=1)

    z = pd.DataFrame(
        dict(
            group=group,
            slot=i,
            split=np.where(r < n, "scored", "extra"),
            side=i // 5,
            rd=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            map=d["map"].to_numpy()[r],
            plant=h[r, -1, i, 13] > 0,
            time=d.seconds.to_numpy()[r],
            gap=distance[np.arange(len(r)), j],
            second_gap=distance[np.arange(len(r)), k],
            hp=h[r, -1, i, 5],
            prior=h[r, -3, j, 5],
            current=h[r, -1, j, 5],
            motion=move(i),
            ally_motion=move(j),
            count=choices.sum(1) + 1,
        )
    )
    z = z.sort_values("time").drop_duplicates(["rd", "slot", "group"])
    rows = []
    # Future labels, isolated from matching columns.
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    assert damage.max() <= 320
    linked = (damage > 0) | (damage.swapaxes(1, 2) > 0)
    first = np.where(damage > 0, damage, 999)
    onset = np.minimum(first[r, i], first[r, :, i]).min(1)
    shared = (linked[r, i] & linked[r, j]).any(1)
    second = (linked[r, i] & linked[r, k]).any(1)
    for mode, cols, scale in [
        ("prior", ["time", "gap", "hp", "motion", "ally_motion", "prior", "count"], [20, 150, 25, 60, 90, 25, 1]),
        ("current", ["time", "gap", "hp", "motion", "ally_motion", "current", "count"], [20, 150, 25, 60, 90, 25, 1]),
        (
            "spacing",
            ["time", "gap", "hp", "motion", "ally_motion", "prior", "count", "second_gap"],
            [20, 150, 25, 60, 90, 25, 1, 300],
        ),
    ]:
        for control in ["neither", "second"]:
            pairs = []
            for _, g in z.groupby(["map", "side", "split", "plant"]):
                l = g[g.group == "nearest"]
                q = g[g.group == control]
                if l.empty or q.empty:
                    continue
                a = l[cols].to_numpy() / scale
                b = q[cols].to_numpy() / scale
                links = cKDTree(a).sparse_distance_matrix(cKDTree(b), 1, p=np.inf, output_type="ndarray")
                u, v = links["i"], links["j"]
                valid = l.rd.to_numpy()[u] != q.rd.to_numpy()[v]
                u, v = u[valid], v[valid]
                used = set()
                for t in np.argsort(((a[u] - b[v]) ** 2).sum(1)):
                    x, y = l.index[u[t]], q.index[v[t]]
                    if x not in used and y not in used:
                        pairs.append((x, y))
                        used.update([x, y])
            for arm, ix in zip(["nearest", control], np.array(pairs).T, strict=True):
                for subset in ["pooled", "scored", "extra"]:
                    p = ix if subset == "pooled" else ix[z.loc[ix, "split"].to_numpy() == subset]
                    lead = onset[p]
                    hit = lead <= 320
                    rows.append(
                        dict(
                            mode=mode,
                            control=control,
                            arm=arm,
                            split=subset,
                            pairs=len(p),
                            rounds=z.loc[p, "rd"].nunique(),
                            contacts=hit.sum(),
                            rate=hit.mean(),
                            useful=((lead >= 64) & hit).sum(),
                            median_lead=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                            shared_nearest=shared[p].sum(),
                            shared_second=second[p].sum(),
                            **z.loc[p, ["time", "gap", "second_gap", "motion", "ally_motion", "hp", "prior", "current"]]
                            .mean()
                            .to_dict(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "backupmatch.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | (df["mode"] == "prior")].iloc[:, :12].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

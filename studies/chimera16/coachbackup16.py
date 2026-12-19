"""Replay-only support check. Use ally health change and spacing from team HUD proxies.
No enemy features. Alert once per player-round per rule. Evaluate first opposing
HP damage in either direction using future labels, never to select alerts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def signals(h):
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    ally = (side[:, None] == side) & ~np.eye(10, dtype=bool) & live[:, None, :]
    r, i = np.where(live & ally.any(2))
    xyz = h[r, -1, :, :3]
    dist = np.linalg.norm(xyz - h[r, -1, i, None, :3], axis=2)
    order = np.where(ally[r, i], dist, np.inf).argsort(1)
    j, k = order[:, :2].T
    delta = h[:, -3, :, 5] - h[:, -1, :, 5]
    recent = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, i].any(1)
    own = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, i]
    ready = (own[:, 0] >= 4) & (own[:, 1] > 0) & (own[:, 2] == 0)
    quiet = (delta[r, i] == 0) & ~recent
    close = dist[np.arange(len(r)), j] <= 600
    hurt = delta[r, j] > 0
    two = ally[r, i].sum(1) >= 2
    second = two & (delta[r, k] > 0)
    common = quiet & close
    return (
        r,
        i,
        j,
        dict(
            near=common,
            injury=common & hurt,
            loaded=common & hurt & ready,
            unready=common & hurt & ~ready,
            near_only=common & hurt & two & ~second,
            second_only=common & ~hurt & second,
            neither=common & ~hurt & two & ~second,
            distant=quiet & ~close & hurt,
        ),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    keys = ["series", "demo", "round", "slot"]
    df = d.iloc[r][["series", "demo", "round", "seconds"]].reset_index(drop=True).assign(slot=i)
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    t = np.where(damage > 0, damage, 999)
    outgoing = t[r, i].min(1)
    incoming = t[r, :, i].min(1)
    first = np.minimum(outgoing, incoming)
    shared = (np.minimum(t[r, i], t[r, :, i]) <= 320) & (np.minimum(t[r, j], t[r, :, j]) <= 320)
    rows = []
    for name, mask in rules.items():
        for split, s in [("scored", r < n), ("extra", r >= n)]:
            idx = df[mask & s].sort_values("seconds").drop_duplicates(keys).index.to_numpy()
            hit = first[idx] <= 320
            useful = hit & (first[idx] >= 64)
            rows.append(
                dict(
                    split=split,
                    rule=name,
                    alerts=len(idx),
                    rounds=df.loc[idx].drop_duplicates(keys[:-1]).shape[0],
                    contacts=hit.sum(),
                    precision=hit.mean(),
                    false_alerts=(~hit).sum(),
                    useful=useful.sum(),
                    useful_rate=useful.mean(),
                    lead=np.median(first[idx][hit]) / 64 if hit.any() else np.nan,
                    shared_target=shared[idx].any(1).sum(),
                    incoming=(incoming[idx] < outgoing[idx]).sum(),
                    outgoing=(outgoing[idx] < incoming[idx]).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "coachbackup.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

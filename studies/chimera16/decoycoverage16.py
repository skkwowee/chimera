"""Audit demo event availability only. Decoy starts do not establish heard shots.
Live is inclusive freeze end to round end. Purchase rows can include later sales.
Recent windows cover the strictly preceding two seconds of the same live round.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources
from history16 import load_forecasts

DIRECT = {"decoy_started", "decoy_firing", "decoy_detonate"}
FIELDS = {
    "weapon_fire": "weapon",
    "item_purchase": "item_name",
    "grenade_thrown": "weapon",
    "player_hurt": "weapon",
    "player_death": "weapon",
    "item_pickup": "item",
}


def audit(job):
    path, key, rows, group = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, end = bounds[rows["round"].to_numpy() - 1].T
    now = start + 64 * rows.seconds.to_numpy()
    demo = DemoParser(str(path))
    listed = set(demo.list_game_events())
    direct = DIRECT | {k for k in listed if "decoy" in k}
    events = dict(demo.parse_events(sorted(direct | FIELDS.keys())))
    out = []
    for k in sorted(direct | FIELDS.keys()):
        f = events.get(k, pd.DataFrame(columns=["tick"]))
        if k in FIELDS and len(f):
            f = f[f[FIELDS[k]].astype(str).str.contains("decoy", case=False)]
        t = f.tick.to_numpy(dtype=np.int64)
        live = (bounds[:, 0, None] <= t) & (bounds[:, 1, None] >= t)
        past = (start[:, None] <= t) & (end[:, None] >= t) & (now[:, None] > t)
        recent = past & (now[:, None] - t <= 128)
        xyz = f[["x", "y", "z"]].notna().all(axis=1).sum() if {"x", "y", "z"} <= set(f) else 0
        out.append(
            dict(
                group=group,
                event=k,
                demos=1,
                listed=int(k in listed),
                with_decoy=int(len(t) > 0),
                events=len(t),
                with_xyz=xyz,
                live_events=live.any(axis=0).sum(),
                live_rounds=live.any(axis=1).sum(),
                rounds=len(bounds),
                forecasts=len(now),
                after_event=past.any(axis=1).sum(),
                within_2s=recent.any(axis=1).sum(),
            )
        )
    return out


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], "scored" if groups[name][0] < n else "extra")
        for path, name in sources()
        if name in groups
    ]
    assert len(jobs) == len(groups) == 83
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = pd.DataFrame([r for batch in pool.map(audit, jobs) for r in batch])
    result.groupby(["group", "event"]).sum().to_csv(OUT / "decoycoverage.csv")


if __name__ == "__main__":
    main()

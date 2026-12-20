"""Separate development cache with last available tick for entirely absent demo frames."""

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    pose = np.load(OUT / "finepose-local.npy")
    live = h[:, -1, :, 5] > 0
    holes = (pose[:, :, :, 5] == 0) & live[:, None, :]
    assert not holes[:, ::4].any()
    keys = d.series.astype(str) + "/" + d.demo
    paths = {name: path for path, name in sources()}
    rows = []
    repaired = np.zeros_like(holes)
    for name, ix in d.groupby(keys).indices.items():
        r, k = np.where(holes[ix].any(2))
        if not len(r):
            continue
        r = ix[r]
        parser = DemoParser(str(paths[name]))
        bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
        starts = bounds[d["round"].to_numpy()[r] - 1, 0]
        tick = starts + 64 * d.seconds.to_numpy(int)[r] - 8 * (16 - k)
        assert ((tick - 1) >= starts).all()
        fields = ["X", "Y", "Z", "yaw", "pitch", "health"]
        raw = parser.parse_ticks(["team_num", *fields], ticks=np.unique(np.r_[starts, tick, tick - 1]).tolist())
        roster = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        assert not np.isin(tick, roster.index.get_level_values(0)).any()
        for i, f, s, t in zip(r, k, starts, tick, strict=True):
            start = roster.loc[s]
            ids = [j for team in (2, 3) for j in sorted(start.index[(start.team_num == team) & (start.health > 0)])]
            assert len(ids) == 10 and len(set(ids)) == 10
            prev = roster.loc[t - 1].loc[ids, fields].to_numpy()
            take = holes[i, f]
            assert np.isfinite(prev[take]).all() and (prev[take, 5] > 0).all()
            pose[i, f, take] = prev[take]
            repaired[i, f, take] = True
            rows.append(dict(split="scored" if i < n else "extra", age_ticks=8 * (16 - f), slots=take.sum()))
    np.testing.assert_array_equal(holes, repaired)
    assert (pose[:, :, :, 5][np.broadcast_to(live[:, None, :], holes.shape)] > 0).all()
    np.save(OUT / "poseprior-local.npy", pose)
    summary = pd.DataFrame(rows).groupby(["split", "age_ticks"]).slots.agg(["size", "sum"]).reset_index()
    summary.to_csv(OUT / "poseprior.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()

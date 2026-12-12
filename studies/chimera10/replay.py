"""Rebuild labels directly from dense replay tracks, independent of extract.py."""

import json
import math
from itertools import combinations

import numpy as np
import pandas as pd
from acquire import lock, root, valid
from demoparser2 import DemoParser


def distance(x):
    return math.fsum(math.dist(a, b) for a, b in combinations(x, 2)) / math.comb(len(x), 2)


def reconstruct(p, d, h):
    parser = DemoParser(str(p))
    freeze = set(parser.parse_event("round_freeze_end").tick)
    ends = parser.parse_event("round_end")
    ends = ends[ends.winner.isin(["T", "CT"])].tick.to_numpy()
    raw = parser.parse_ticks(["team_num", "health", "X", "Y"]).sort_values("tick")
    result = []
    for (start, side), g in d.groupby(["freeze", "side"]):
        assert start in freeze
        end = int(ends[ends > start].min())
        stop = min(end, start + 35 * 64)
        a, b = raw.tick.searchsorted([start, stop + 1])
        segment = raw.iloc[a:b]
        live = segment[(segment.team_num == side + 2) & (segment.health > 0)]
        ids = sorted(live[live.tick == start].steamid)
        assert len(ids) == 5
        pos = (
            live.pivot(index="tick", columns="steamid", values=["X", "Y"])
            .reindex(index=range(start, stop + 1), columns=pd.MultiIndex.from_product([["X", "Y"], ids]))
            .to_numpy(dtype=float)
            .reshape(-1, 2, 5)
            .transpose(0, 2, 1)
        )
        for r in g.itertuples():
            t = r.seconds * 64
            hist = pos[t - 256 : t + 1 : 32]
            alive = np.isfinite(hist).all(axis=2)
            stored = h[r.Index]
            np.testing.assert_array_equal(alive, stored[:, :, 2] > 0)
            np.testing.assert_allclose(hist[alive], stored[:, :, :2][alive], rtol=0, atol=0.001)
            active = alive[-1]
            assert active.sum() == r.alive
            baseline = distance(pos[t, active])
            future = pos[t : t + 321, active]
            assert r.full == (len(future) == 321)
            changes = []
            for step in [32, 1]:
                last = [track[np.isfinite(track).all(axis=1)][-1] for track in future[::step].transpose(1, 0, 2)]
                changes.append(distance(last) - baseline)
            assert (changes[0] > 100) == r.expanded
            result.append((r.Index, *changes, r.full and np.isfinite(future).all()))
    return result


def main():
    d = pd.read_csv(root / "predictions.csv")
    h = np.load(root / "history.npy")
    rows = []
    for series in lock["cohort"]:
        for f in series["maps"]:
            p = root / f["path"]
            assert valid(p, f)
            sub = d[(d.series == series["series"]) & (d.demo == p.stem)]
            rows.extend(reconstruct(p, sub, h))
            print(p, len(rows), flush=True)
    a = pd.DataFrame(rows, columns=["index", "grid", "native", "complete"]).set_index("index").sort_index()
    np.testing.assert_array_equal(a.index, d.index)
    a.to_csv(root / "replay.csv")
    y = (a.native > 100).astype(int)
    summary = dict(verified=len(a), changed=int((y != d.expanded).sum()))
    for name, mask in {
        "native": d.index == d.index,
        "complete": a.complete,
        "native_sparse": d.seconds.isin([4, 14, 24]),
    }.items():
        loss = d.loc[mask, ["neural", "blend"]].sub(y[mask], axis=0).pow(2).groupby(d.event[mask]).mean()
        gain = loss.neural - loss.blend
        boot = np.random.default_rng(913).choice(gain.to_numpy(), (20000, len(gain))).mean(axis=1)
        summary[name] = dict(
            windows=int(mask.sum()),
            events=len(loss),
            wins=int((gain > 0).sum()),
            gain=gain.mean(),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            **loss.mean().to_dict(),
        )
    print(summary)
    (root / "replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Build the locked replay cache in isolation. No models or performance metrics."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from demoparser2 import DemoParser
from features14 import HERE, OUT, labels, pair

from build import one, rounds, valid  # isort: skip

sys.path.insert(0, str(HERE.parent / "chimera13"))
from geometry import distances, graph

DEST = OUT / "confirmation"
LOCK = HERE / "confirmation.json"


def endpoints(p, sub):
    # Same freeze roster and tick alignment as Chimera 12 endpoint.py.
    parser = DemoParser(str(p))
    pairs = rounds(parser)
    stamps = np.array([pairs[n - 1] for n in sub["round"]])
    now = stamps[:, 0] + sub.seconds.values * 64
    future = now + 320
    terminal = future >= stamps[:, 1]
    ticks = np.unique(np.concatenate([stamps[:, 0], now, future[~terminal]]))
    raw = parser.parse_ticks(["team_num", "health"], ticks=ticks.tolist())
    raw = raw[raw.team_num.isin([2, 3])]
    # Use the five live players at freeze end, matching the history parser.
    starts = np.unique(stamps[:, 0])
    raw = raw.copy()
    raw["start"] = starts[np.searchsorted(starts, raw.tick, side="right") - 1]
    ids = raw.loc[(raw.tick == raw.start) & (raw.health > 0), ["start", "team_num", "steamid"]]
    assert ids.groupby(["start", "team_num"]).size().eq(5).all()
    raw = raw.merge(ids, on=["start", "team_num", "steamid"], validate="many_to_one")
    groups = raw.groupby(["tick", "team_num"])
    health = groups.health.agg(lambda h: (h > 0).sum()).unstack()
    counts = groups.steamid.nunique().unstack()
    health = health.where(counts == 5)
    data = pd.DataFrame(dict(idx=sub.index, remaining=stamps[:, 1] - now, ended=terminal))
    for side in (2, 3):
        data[f"now{side}"] = health[side].reindex(now).to_numpy()
        data[f"next{side}"] = health[side].reindex(future).to_numpy()
        data.loc[terminal, f"next{side}"] = np.nan
    return data


def extract(series, f):
    p = DEST / f["path"]
    if not valid(p, f):
        raise ValueError(f"Replay digest mismatch {p.name}")
    rows, h, actions, counts = one(p)
    d = pd.DataFrame(rows, columns=["round", "seconds", "win"])
    assert d["round"].nunique() == counts["rounds"]
    d = d.assign(
        fold=-2,
        series=series["series"],
        event=series["event"],
        demo=p.stem,
        map=p.stem.split("-")[-1],
        pair=pair(p.stem),
    )
    a = endpoints(p, d)
    y = labels(d, a, h[:, -1, :, 5] > 0)
    assert (y >= 0).all() and h.shape == (len(d), 17, 10, 14)
    return d, h, actions, y, counts


def routes(d, h):
    reference = json.loads((HERE.parent / "chimera13/geometry.json").read_text())
    r = np.full((*h.shape[:3], 4), np.nan, dtype=np.float32)
    for name, g in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == reference[name]["sha256"]
        tree, paths = graph(path)
        for ix in np.array_split(g.index.to_numpy(), 1 + len(g) // 128):
            block, _ = distances(h[ix].reshape(-1, 10, 14), tree, paths)
            r[ix] = block.reshape(-1, 17, 10, 4)
        print(name, len(g), flush=True)
    assert np.isfinite(r).all()
    return r


def main():
    audit = {}
    parts = []
    for series in json.loads(LOCK.read_text())["cohort"]:
        for f in series["maps"]:
            if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                raise SystemExit("cutoff")
            d, h, a, y, counts = extract(series, f)
            audit[f["path"]] = counts
            print(f["path"], counts, flush=True)
            parts.append((d, h, a, y))
    frames, histories, actions, targets = zip(*parts, strict=True)
    d = pd.concat(frames, ignore_index=True)
    assert len(audit) == 17 and d.series.nunique() == 6 and d.pair.nunique() == 6
    assert not d.duplicated(["series", "demo", "round", "seconds"]).any()
    h = np.concatenate(histories)
    r = routes(d, h)
    cache = DEST / "cache"
    cache.mkdir(exist_ok=True)
    d.to_csv(cache / "rows.csv", index=False)
    for name, array in [
        ("history", h),
        ("routes", r),
        ("behavior", np.concatenate(actions)),
        ("labels", np.concatenate(targets)),
    ]:
        np.save(cache / f"{name}.npy", array)
    (cache / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("verified", len(audit), len(d), flush=True)


if __name__ == "__main__":
    main()

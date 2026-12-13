"""Recover five-second endpoints including round conclusions from the original replays."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from build import HERE, OUT, rounds, valid
from demoparser2 import DemoParser


def sources():
    for batch in ("10", "11"):
        for r in json.loads((HERE.parent / f"chimera{batch}/series.json").read_text())["cohort"]:
            for f in r["maps"]:
                yield r["series"], f, Path("outputs/chimera" + batch) / f["path"]
    for f in json.loads((HERE / "extra.json").read_text()):
        yield f["series"], f, Path.home() / ".cache/huggingface/hub/datasets--skkwowee--chimera-cs2/blobs" / f["sha256"]


def main():
    audit = sys.argv[1:] == ["--audit"]
    dest = OUT / ("endpoint_check" if audit else "endpoint")
    dest.mkdir(exist_ok=True)
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in [OUT, OUT / "extra"]], ignore_index=True)
    seen = set()
    for series, f, p in sources():
        name = Path(f["path"]).stem
        sub = d[(d.series == series) & (d.demo == name)]
        if not len(sub):
            continue
        file = dest / f"{series}-{name}.csv"
        assert file not in seen
        seen.add(file)
        if file.exists() and not pd.read_csv(file)[["now2", "now3"]].isna().any().any():
            continue
        assert valid(p, f)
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
        data.to_csv(file, index=False)
        print(file, len(data), int(terminal.sum()), flush=True)
    joined = pd.concat([pd.read_csv(p) for p in sorted(seen)]).sort_values("idx")
    np.testing.assert_array_equal(joined.idx, d.index)
    joined.to_csv(dest / "labels.csv", index=False)
    if audit:
        pd.testing.assert_frame_equal(pd.read_csv(OUT / "endpoint/labels.csv"), pd.read_csv(dest / "labels.csv"))
    print("complete", len(joined), len(seen))


if __name__ == "__main__":
    main()

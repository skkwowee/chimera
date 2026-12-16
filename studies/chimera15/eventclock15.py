"""Align past game objective events to existing spectator replay windows."""

import sys

import numpy as np
import pandas as pd
from objectives15 import HERE, OUT, DemoParser, sources

sys.path.insert(0, str(HERE.parent / "chimera10"))
from extract import rounds


def main():
    root = OUT.parent / "chimera12"
    d = pd.concat([pd.read_csv(root / s / "rows.csv") for s in (".", "extra")], ignore_index=True)
    names = d.series.astype(str) + "/" + d.demo
    flag = np.concatenate([np.load(root / s / "history.npy", mmap_mode="r")[:, :, 0, 13] > 0 for s in (".", "extra")])
    obs = np.zeros((len(d), 4), np.float32)
    done = set()
    cache = OUT / "clock_local"
    cache.mkdir(exist_ok=True)
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        filename = cache / (name.replace("/", "_") + ".npy")
        if not filename.exists():
            replay = DemoParser(str(path))
            pairs = rounds(replay)
            events = replay.parse_event("bomb_planted", player=["X", "Y", "Z"])
            table = np.full((len(pairs), 4), np.nan)
            for i, (start, end) in enumerate(pairs):
                e = events[(events.tick >= start) & (events.tick < end)]
                assert len(e) <= 1
                if len(e):
                    table[i] = e[["tick", "user_X", "user_Y", "user_Z"]].to_numpy()[0]
                    table[i, 0] -= start
            np.save(filename, table)
        table = np.load(filename)
        rows = table[d.iloc[ix]["round"].to_numpy() - 1]
        elapsed = d.iloc[ix].seconds.to_numpy() * 64 - rows[:, 0]
        keep = (elapsed >= 0) & flag[ix, -1] & np.isfinite(rows).all(1)
        obs[ix[keep], 0] = elapsed[keep] / 64
        obs[ix[keep], 1:] = rows[keep, 1:]
        done.add(name)
        print(len(done), len(ix), int(keep.sum()), int(flag[ix, -1].sum()), flush=True)
    assert done == set(names)
    present = np.any(obs[:, 1:] != 0, axis=1)
    assert (obs[:, 0] >= 0).all() and not (present & ~flag[:, -1]).any()
    # Check the exact event time against each half-second flag.
    inferred = (obs[:, 0, None] >= np.arange(16, -1, -1) * 0.5) & present[:, None]
    mismatch = (inferred != flag).sum(1)
    print("available, flagged, mismatched frames", present.sum(), flag[:, -1].sum(), mismatch.sum())
    assert mismatch.sum() == 0
    np.save(OUT / "clock_local.npy", obs)


if __name__ == "__main__":
    main()

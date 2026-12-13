"""Extract anonymous ten-player trajectories from cached spectator replays."""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from demoparser2 import DemoParser

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chimera10"))
from acquire import valid
from extract import rounds

OUT = Path("outputs/chimera12")
FIELDS = [
    "X",
    "Y",
    "Z",
    "yaw",
    "pitch",
    "health",
    "armor_value",
    "current_equip_value",
    "balance",
    "team_rounds_total",
    "is_walking",
    "duck_amount",
    "is_airborne",
    "is_bomb_planted",
]
FOLDS = [
    [2389664, 2376881],
    [2378916, 2378459],
    [2370931, 2369505],
    [2389279, 2375770],
    [2385966, 2374309],
    [2382614, 2372330],
    [2382689, 2371545],
    [2381917, 2370724],
]


def one(p):
    d = DemoParser(str(p))
    pairs = rounds(d)
    ends = d.parse_event("round_end")
    winners = dict(zip(ends.tick, ends.winner, strict=True))
    ticks = np.unique([t for s, e in pairs for t in range(s, min(s + 125 * 64, e - 1) + 1, 32)])
    raw = d.parse_ticks(FIELDS + ["team_num", "last_place_name"], ticks=ticks.tolist())
    raw["place"] = pd.factorize(raw.last_place_name.replace("", None))[0]
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert raw.index.is_unique
    rows = []
    hist = []
    labels = []
    counts = Counter(rounds=len(pairs))
    for n, (s, e) in enumerate(pairs):
        if s not in raw.index.get_level_values(0):
            counts["no_start"] += 1
            continue
        at = raw.loc[s]
        ids = [sorted(at.index[(at.team_num == team) & (at.health > 0)]) for team in (2, 3)]
        if list(map(len, ids)) != [5, 5]:
            counts["bad_roster"] += 1
            continue
        grid = pd.MultiIndex.from_product([range(s, min(s + 125 * 64, e - 1) + 1, 32), ids[0] + ids[1]])
        z = (
            raw.reindex(grid)[FIELDS + ["team_num", "place"]]
            .to_numpy(dtype=np.float32)
            .reshape(-1, 10, len(FIELDS) + 2)
        )
        for sec in range(10, 121, 5):
            t = sec * 2
            if t >= len(z):
                break
            a = z[t - 16 : t + 1]
            if not np.isfinite(a).all() or not (a[:, :, -2] == np.repeat([2, 3], 5)).all():
                counts["missing_history"] += 1
                continue
            if (np.diff((a[:, :, 5] > 0).astype(int), axis=0) > 0).any():
                counts["revival"] += 1
                continue
            if not all((a[-1, :, 5] > 0).reshape(2, 5).any(1)):
                counts["empty_side"] += 1
                continue
            y = np.full((10, 5), -1, dtype=np.int8)
            if t + 10 < len(z):
                fut = z[t : t + 11]
                ok = np.isfinite(fut).all((0, 2)) & (fut[:, :, 5] > 0).all(0)
                delta = fut[-1] - fut[0]
                changes = np.stack(
                    [
                        np.linalg.norm(delta[:, :3], axis=1) > 200,
                        abs((delta[:, 3] + 180) % 360 - 180) > 45,
                        delta[:, -1] != 0,
                        (fut[1:, :, 11] > 0.5).any(0),
                        (fut[1:, :, 10] > 0).any(0),
                    ],
                    axis=1,
                )
                y[ok] = changes[ok]
                y[(fut[:, :, -1] < 0).any(0), 2] = -1
            rows.append([n + 1, sec, int(winners[e] == "T")])
            hist.append(a[:, :, : len(FIELDS)])
            labels.append(y)
            counts["windows"] += 1
    return rows, np.stack(hist), np.stack(labels), counts


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    hist = []
    labels = []
    audit = {}
    for batch in ("10", "11"):
        for r in json.loads((HERE.parent / ("chimera" + batch) / "series.json").read_text())["cohort"]:
            k = r["series"]
            fold = next(i for i, g in enumerate(FOLDS) if k in g)
            for f in r["maps"]:
                if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                    raise SystemExit("deadline")
                p = Path("outputs/chimera" + batch) / f["path"]
                assert valid(p, f)
                data, x, y, c = one(p)
                print(k, p.stem, c, flush=True)
                audit[f["path"]] = c
                rows.extend([[fold, k, r["event"], p.stem, p.stem.split("-")[-1], *row] for row in data])
                hist.append(x)
                labels.append(y)
    df = pd.DataFrame(rows, columns=["fold", "series", "event", "demo", "map", "round", "seconds", "win"])
    assert df.demo.nunique() == 35 and df.series.nunique() == 16
    df.to_csv(OUT / "rows.csv", index=False)
    np.save(OUT / "history.npy", np.concatenate(hist))
    np.save(OUT / "behavior.npy", np.concatenate(labels))
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(df.groupby("fold").size(), flush=True)


if __name__ == "__main__":
    main()

"""Extract paired windows without accessing predictions."""

import json
from collections import Counter

import numpy as np
import pandas as pd
from acquire import lock, root, valid
from demoparser2 import DemoParser

I, J = np.triu_indices(5, 1)


def rounds(d):
    starts = d.parse_event("round_start")
    freezes = d.parse_event("round_freeze_end").tick.to_numpy()
    ends = d.parse_event("round_end")
    ends = ends[ends.winner.isin(["T", "CT"])]
    # Demo event counters can include void rounds. Use the actual scoreboard.
    board = d.parse_ticks(["total_rounds_played", "is_warmup_period"], ticks=freezes.tolist())
    board = board[~board.is_warmup_period][["tick", "total_rounds_played"]].drop_duplicates().sort_values("tick")
    if not board.tick.is_unique or not board.total_rounds_played.is_monotonic_increasing:
        raise ValueError("ambiguous scoreboard")
    final = board.drop_duplicates("total_rounds_played", keep="last")
    if len(final) < 13 or list(final.total_rounds_played) != list(range(len(final))):
        raise ValueError("incomplete scoreboard")
    pairs = []
    winners = []
    for n, f in enumerate(final.tick, 1):
        s = starts[starts.tick < f]
        if s.empty or s.iloc[-1]["round"] != n:
            raise ValueError("no matching start")
        next_start = starts.tick[starts.tick > f]
        e = ends[ends.tick > f]
        if len(next_start):
            e = e[e.tick <= next_start.min()]
        if len(e) != 1:
            raise ValueError("ambiguous end")
        pairs.append((int(f), int(e.tick.iloc[0])))
        winners.append(e.winner.iloc[0])
    # MR12 regulation, then MR3 halves. Track the team starting on T.
    score = [0, 0]
    for k, winner in enumerate(winners):
        swap = k >= 12 if k < 24 else ((k - 24) // 3) % 2 == 0
        score[int((winner == "CT") ^ swap)] += 1
        target = 13 if k < 24 else 16 + 3 * ((k - 24) // 6)
        if (max(score) == target) != (k == len(winners) - 1):
            raise ValueError(f"unexpected score at round {k + 1}: {score}")
    return pairs


def windows(pos, start, end, counts):
    for sec in range(4, 31, 2):
        t = 2 * sec
        if start + 64 * sec >= end:
            counts["after_end"] += 1
            continue
        x = pos[t - 8 : t + 1]
        live = x[-1, :, 2] > 0
        if not np.isfinite(x).all() or not x[:, live, 2].all():
            counts["missing_history"] += 1
            continue
        keep = live[I] & live[J]
        if not keep.any():
            counts["too_few"] += 1
            continue
        stop = min(t + 10, (end - start) // 32)
        future = pos[t : stop + 1]
        if not np.isfinite(future[:, live]).all():
            counts["missing_future"] += 1
            continue
        last = np.where(future[:, :, 2] > 0, np.arange(len(future))[:, None], 0).max(0)
        xy = future[last, np.arange(5), :2]

        def spread(p, mask=keep):
            return np.linalg.norm(p[I] - p[J], axis=1)[mask].mean()

        delta = spread(xy) - spread(x[-1, :, :2])
        full = stop == t + 10
        counts["full" if full else "truncated"] += 1
        yield sec, int(delta > 100), full, int(live.sum()), x


def extract(p):
    d = DemoParser(str(p))
    name = d.parse_header()["map_name"]
    if name != "de_" + p.stem.split("-")[-1]:
        raise ValueError("map mismatch")
    pairs = rounds(d)
    ticks = np.unique([start + k * 32 for start, _ in pairs for k in range(71)])
    df = d.parse_ticks(["X", "Y", "team_num", "health"], ticks=ticks.tolist())
    df["live"] = (df.health > 0).astype(float)
    counts = Counter()
    rows = []
    hist = []
    for side in [0, 1]:
        a = df[df.team_num == side + 2].set_index(["tick", "steamid"])[["X", "Y", "live"]]
        if not a.index.is_unique:
            raise ValueError("duplicate tick")
        for start, end in pairs:
            if start not in a.index.get_level_values(0):
                counts["missing_roster"] += 14
                continue
            roster = a.loc[start]
            ids = roster.index[roster.live > 0].sort_values()
            if len(ids) != 5:
                counts["missing_roster"] += 14
                continue
            grid = pd.MultiIndex.from_product([start + 32 * np.arange(71), ids])
            pos = a.reindex(grid).to_numpy(dtype=np.float32).reshape(71, 5, 3)
            for sec, y, full, alive, x in windows(pos, start, end, counts):
                rows.append(
                    dict(
                        demo=p.stem, map=name, freeze=start, side=side, seconds=sec, expanded=y, full=full, alive=alive
                    )
                )
                hist.append(x)
    assert sum(counts.values()) == 28 * len(pairs) and rows
    return pd.DataFrame(rows), np.stack(hist), dict(rounds=len(pairs), **counts)


def build():
    frames = []
    histories = []
    audit = {}
    for r in lock["cohort"]:
        for f in r["maps"]:
            p = root / f["path"]
            if not valid(p, f):
                raise ValueError(str(p))
            frame, h, details = extract(p)
            print(p, details, flush=True)
            audit[f["path"]] = details
            frames.append(frame.assign(event=r["event"], series=r["series"]))
            histories.append(h)
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(["series", "demo", "freeze", "seconds", "side"]).any()
    data.to_csv(root / "windows.csv", index=False)
    np.save(root / "history.npy", np.concatenate(histories))
    (root / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build()

"""Rank opposite five-second swings across comparable rounds of the same map and half."""

import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine
from features14 import HERE, OUT, ROOT
from score_identity14 import FIXED, predictions
from search14 import target


def candidates(d, h, y):
    # Only regulation. Match observed states without using forecasts.
    frame = d.loc[(y >= 0) & d["round"].between(1, 24), ["series", "demo", "round", "seconds"]].copy()
    frame["half"] = (frame["round"] - 1) // 12
    now = h[frame.index, -1].reshape(-1, 2, 5, 14)
    active = now[..., 5] > 0
    frame["objective"] = now[:, 0, 0, 13]
    for side in range(2):
        frame[f"live{side}"] = active[:, side].sum(1)
        for key, j in [("hp", 5), ("equip", 7)]:
            frame[f"{key}{side}"] = (now[:, side, :, j] * active[:, side]).sum(1)
    frame["label"] = y[frame.index]
    frame["row"] = frame.index
    keys = ["series", "demo", "half", "objective", "live0", "live1"]
    pairs = frame[frame.label == 1].merge(frame[frame.label == 0], on=keys, suffixes=("_up", "_down"))
    pairs = pairs[pairs.round_up != pairs.round_down].copy()
    for k in ["seconds", "hp0", "hp1", "equip0", "equip1"]:
        pairs[k] = (pairs[k + "_up"] - pairs[k + "_down"]).abs()
    pairs["health"] = pairs[["hp0", "hp1"]].max(axis=1)
    pairs["resources"] = pairs[["equip0", "equip1"]].max(axis=1)
    return pairs, len(frame)


def select(pairs, seconds, hp, equipment):
    valid = (pairs.seconds <= seconds) & (pairs.health <= hp) & (pairs.resources <= equipment)
    sub = pairs[valid].copy()
    sub["cost"] = sub.seconds / seconds + sub.health / hp + sub.resources / equipment
    used = set()
    selected = []
    for row in sub.sort_values(["cost", "row_up", "row_down"]).itertuples():
        if row.row_up in used or row.row_down in used:
            continue
        selected.append(row.Index)
        used.update((row.row_up, row.row_down))
    out = sub.loc[selected]
    assert len(used) == 2 * len(out) > 0
    return out


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = target(d, np.load(OUT / "labels.npy"), "direction")[idx]
    pairs, eligible = candidates(d.iloc[idx], np.load(ROOT / "history.npy", mmap_mode="r"), y)
    kind, name, epoch = FIXED["direction"]
    prob = {
        mode: predictions(d, idx, mode, kind, epoch, "direction")[:, 1] for mode in ["static", "average", "shuffle"]
    }
    prob["intact"] = read(d, idx, name, "direction")[:, 1]
    spec = json.loads((HERE / "development/pool12.json").read_text())["direction"]
    preds = {n: read(d, idx, n, "direction") for n in spec["neural"] + spec["trees"]}
    prob["pool12"] = combine(preds, **{k: spec[k] for k in ("neural", "trees", "share", "power")})[:, 1]
    rows = []
    for level, limits in [("broad", (20, 100, 10000)), ("tight", (10, 50, 5000))]:
        chosen = select(pairs, *limits)
        up, down = chosen.row_up.to_numpy(), chosen.row_down.to_numpy()
        assert (y[up] == 1).all() and (y[down] == 0).all()
        scores = {}
        for k, p in prob.items():
            diff = p[up] - p[down]
            scores[k] = chosen.assign(hit=(diff > 0) + 0.5 * (diff == 0)).groupby("series").hit.mean()
        for k, s in scores.items():
            rows.append(
                dict(
                    level=level,
                    model=k,
                    eligible=eligible,
                    pairs=len(up),
                    series=len(s),
                    accuracy=s.mean(),
                    above_half=int((s > 0.5).sum()),
                    gain_vs_static=(s - scores["static"]).mean(),
                    better_than_static=int((s > scores["static"]).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "matched.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

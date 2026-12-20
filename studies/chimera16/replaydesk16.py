"""Export local, outcome-blind commentary for scored development snapshots.
Run after plantcall16, coachspace16 and flightrace16. Never ship local replay rows.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from coachclock16 import prompt
from coachspace16 import callout
from firstrike16 import I, J
from history16 import DEST, OUT, development, load_forecasts
from supportline16 import barriers


def player(i):
    return ("T" if i < 5 else "CT") + str(int(i) % 5 + 1)


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    hist = development()[1][:n]
    h = hist[:, -1]
    rows = []

    def add(r, i, mode, topic, line):
        d = dev.iloc[r]
        rows.append(
            dict(
                series=d.series,
                demo=d.demo,
                round=d["round"],
                seconds=d.seconds,
                map=d["map"],
                audience=mode,
                slot=player(i),
                topic=topic,
                text=line,
            )
        )

    age = np.load(OUT / "flight-local.npy", mmap_mode="r")[:n, I, 0]
    p = np.load(OUT / "flightrace-maps-local.npz")["full"][:, :50]
    ranks = np.where((age > 0) & (105 - age >= 64), p, -1)
    for r in np.flatnonzero(ranks.max(1) >= 0.50):
        edge = ranks[r].argmax()
        i, j = I[edge], J[edge]
        add(r, i, "spectator", "grenade", f"{player(i)}'s HE could catch {player(j)}.")
    assert len(rows) == 94
    # Predictions only. The first qualifying call consumes the round.
    with np.load(OUT / "plantcall-maps-local.npz") as cast:
        ix = cast["ix"]
        plant = cast["full"][:, 1:]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:n, -1]
    calls = dev.iloc[ix].assign(pos=np.arange(len(ix)))
    first = calls[plant.max(1) >= 0.6].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    for k in first.pos:
        r = ix[k]
        i = inv[r].argmax()
        assert inv[r].sum() == 1
        if zone[r, i]:
            continue
        choice = "nearer" if plant[k].argmax() == 0 else "farther"
        add(
            r,
            i,
            "spectator",
            "plant",
            f"{player(i)} has the bomb. Watch the {choice} site for a plant in the next 20 seconds.",
        )
    ongoing = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n, -1, :, 3] > 0
    elapsed = np.load(DEST / "clock_local.npy", mmap_mode="r")[:n, 0]
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[:n, -1]
    moving = np.linalg.norm(h[:, :, :2] - hist[:, -3, :, :2], axis=2) >= 100
    for r, i in zip(*np.where((h[:, :, 13] > 0) & (h[:, :, 5] > 0) & ~ongoing & (np.arange(10) >= 5)), strict=True):
        if kit[r, i] not in (0, 1):
            continue
        line, budget = prompt(float(elapsed[r]), bool(kit[r, i]), bool(moving[r, i]))
        if line and budget > 0:
            add(r, i, "player", "prepare" if budget > 5 else "urgent", line)
    risk = np.load(OUT / "coachspace-maps-local.npz")
    for idx in np.flatnonzero((risk["spacing"] >= 0.2) & (risk["gap"] >= 600)):
        r, i = risk["r"][idx], risk["i"][idx]
        add(r, i, "review", "spacing", callout(risk["gap"][idx]))
    r0, i0, j0, rules = signals(hist)
    ix = np.flatnonzero(rules["injury"])
    blocked, detour = barriers(r0[ix], i0[ix], j0[ix])
    for u, wall, long_path in zip(ix, blocked, detour, strict=True):
        message = f"{player(j0[u])} just lost health nearby. Could you cover their next move?"
        if wall and long_path:
            message = f"{player(j0[u])} took damage. The direct route looks blocked. Where could you regroup?"
        elif wall:
            message = f"{player(j0[u])} took damage nearby. The direct line looks blocked. Which angle could you cover?"
        add(
            r0[u],
            i0[u],
            "review",
            "support",
            message,
        )
    feed = pd.DataFrame(rows).sort_values(["series", "demo", "round", "seconds", "slot", "topic"])
    feed = feed.drop_duplicates(["series", "demo", "round", "audience", "slot", "topic"])
    assert (feed.topic == "support").sum() == 445
    assert not feed.isna().any().any()
    assert set(feed.loc[feed.audience == "player", "topic"]) == {"prepare", "urgent"}
    for name, group in feed.groupby("audience"):
        group.to_csv(OUT / f"replaydesk-{name}-local.csv", index=False)
        print(name, len(group))
        print(group.drop_duplicates("topic")[["topic", "text"]].to_string(index=False))


if __name__ == "__main__":
    main()

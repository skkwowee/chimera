"""Offline spectator exercise from gaplanes16 development forecasts.
All 50% calls, including misses. Only reveal uses subsequent damage.
The diagram shows measured motion and yaw. It does not draw future paths.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gaplanes16 import calls
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts


def route(grid, r, edge):
    # Hold the observer still and advance the opposing torso along each
    # hypothesized path. Earliest clear time, then prefer straight movement.
    k, path = np.where(grid[r, edge, 0, :, 0, 1:])
    if not len(k):
        return None
    return [(int(k[0]) + 1) / 2, int(path[0])]


def main():
    d = load_forecasts()[0]
    history = development()[1]
    with np.load(OUT / "gaplanes-maps-local.npz") as z:
        r = z["r"]
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
        pick = calls(rd, d.seconds.to_numpy()[r], z["forward"], z["quiet_forward"], 0.5)
        assert len(pick) == len(np.unique(rd[pick])) == 332
        rows, i, j = (z[k][pick] for k in ("r", "i", "j"))
        scores = np.c_[z["forward"][pick], z["base"][pick], z["reverse"][pick]]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    assert not rays[rows, -1, i, j].any() and not rays[rows, -1, j, i].any()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    tick = np.c_[gun[rows, i, j, 0], gun[rows, j, i, 0]]
    hit = np.where((tick > 0) & (tick <= 192), tick, 0)
    first = np.where(hit > 0, hit, 999).min(1)
    assert (first <= 192).sum() == 216 and ((first >= 64) & (first <= 192)).sum() == 97
    check = pd.read_csv(OUT / "gaplanes.csv").query(
        "split=='maps' and model=='forward' and scope=='quiet_forward' and level==0.5"
    )
    np.testing.assert_allclose(check.iloc[0][["calls", "hits", "at_least_1s"]].astype(float), [len(rows), 216, 97])
    # Build the audit trail from the four half-second bins before the
    # forecast. The viewer keeps these separate from the future reveal.
    with np.load(OUT / "demosound-local.npz") as a:
        assert a["available"][rows].all()
        reach = steps(history, rows, a["events"][rows, -4:, :, 1])
    with np.load(OUT / "pastview-local.npz") as a:
        potential = a["possible"][rows, -4:]
        smoke = a["smoke"][rows, -4:]
        flash = a["flash"][rows, -4:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][rows]
    assert reach.shape == potential.shape == smoke.shape == (len(rows), 4, 10, 10)
    assert fire.shape == flash.shape == (len(rows), 4, 10)
    assert not potential[np.arange(len(rows)), -1, i, j].any()
    assert not potential[np.arange(len(rows)), -1, j, i].any()
    cards = []
    clocks = {}
    for k, r in enumerate(rows):
        frame = d.iloc[r]
        demo = str(frame.demo)
        key = (str(frame.series) + "/" + demo).replace("/", "_")
        if key not in clocks:
            with np.load(OUT / "smokecenters_local" / (key + ".npz")) as z:
                clocks[key] = z["rounds"]
        rnd = int(frame["round"])
        start, end = clocks[key][rnd - 1]
        now = int(start + 64 * frame.seconds)
        assert start <= now <= end
        t, c = int(i[k]), int(j[k])
        routes = [route(grid, r, 5 * c + t), route(grid, r, 5 * t + c - 5)]
        assert any(routes)
        x = history[r, -3:]
        players = []
        for slot in range(10):
            if x[-1, slot, 5] <= 0:
                continue
            assert (x[:, slot, 5] > 0).all()
            recent = history[r, -5:, slot]
            assert (recent[:, 5] > 0).all()
            enemies = np.arange(10) // 5 != slot // 5
            movement = np.linalg.norm(np.diff(recent[:, :3], axis=0), axis=1)
            turn = (np.diff(recent[:, 3]) + 180) % 360 - 180
            log = []
            for b in range(4):
                sound = reach[k, b, :, slot]
                log.append(
                    dict(
                        step=[[int(v), int(sound[v])] for v in np.flatnonzero(sound > 0)],
                        possible=np.flatnonzero(potential[k, b, slot] & enemies).tolist(),
                        smoke=np.flatnonzero(smoke[k, b, slot] & enemies & (history[r, b - 4, :, 5] > 0)).tolist(),
                        flashed=bool(flash[k, b, slot] > 0),
                        shots=int(fire[k, b, slot]),
                        move=round(float(movement[b])),
                        turn=round(float(turn[b])),
                        lost=int(recent[b, 5] - recent[b + 1, 5]),
                    )
                )
            players.append(
                dict(
                    id=slot,
                    log=log,
                    xy=np.rint(x[:, slot, :2]).astype(int).tolist(),
                    yaw=round(float(x[-1, slot, 3]), 1),
                    hp=int(x[-1, slot, 5]),
                )
            )
        cards.append(
            dict(
                map=str(frame["map"]),
                demo=demo,
                round=rnd,
                tick=now,
                seconds=round(float(frame.seconds), 2),
                pair=[t, c],
                routes=routes,
                players=players,
                scores=scores[k].round(5).tolist(),
                distance=round(float(np.linalg.norm(x[-1, t, :3] - x[-1, c, :3]))),
                height=round(float(x[-1, t, 2] - x[-1, c, 2])),
                reveal=hit[k].tolist(),
            )
        )
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    data = json.dumps(cards, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__CARDS__") == 1
    path = folder / "lanes.html"
    path.write_text(template.replace("__CARDS__", data))
    index = folder / "index.html"
    if index.exists() and "lanes.html" not in index.read_text():
        link = '<p><a href="lanes.html">Around the corner · 332 pair forecasts</a></p>'
        content = index.read_text()
        assert "<nav>" in content
        index.write_text(content.replace("<nav>", link + "<nav>", 1))
    print(path, len(cards), len(clocks), len(set(v["map"] for v in cards)))


if __name__ == "__main__":
    main()

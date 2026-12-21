"""Offline spectator exercise from gaplanes16 development forecasts.
All 50% calls, including misses. Only reveal uses future outcomes.
The diagram shows measured motion and yaw. It does not draw future paths.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapconsequence16 import labels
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
    extra = OUT / "gaplanehold-maps-local.npz"
    with np.load(OUT / "gaplanes-maps-local.npz") as z:
        r = z["r"]
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
        pick = calls(rd, d.seconds.to_numpy()[r], z["forward"], z["quiet_forward"], 0.5)
        assert len(pick) == len(np.unique(rd[pick])) == 332
        new = np.empty(0, dtype=int)
        context = np.full(len(r), np.nan)
        if extra.exists():
            with np.load(extra) as candidate:
                mask = z["quiet_forward"]
                for key in ("r", "i", "j"):
                    np.testing.assert_array_equal(z[key][mask], candidate[key][candidate["quiet"]])
                context[mask] = candidate["both"][candidate["quiet"]]
                new = calls(rd, d.seconds.to_numpy()[r], context, mask, 0.5)
                assert len(new) == len(np.unique(rd[new])) == 338
        union = np.union1d(pick, new)
        original = np.isin(union, pick)
        revised = np.isin(union, new)
        rows, i, j = (z[k][union] for k in ("r", "i", "j"))
        scores = np.c_[z["forward"][union], z["base"][union], z["reverse"][union]]
        if len(new):
            assert np.isfinite(context[union]).all()
            scores = np.c_[scores, context[union]]
    switch_file = OUT / "gaplaneally-maps-local.npz"
    alternatives = {}
    if len(new) and switch_file.exists():
        with np.load(switch_file) as cam:
            ids = list(zip(cam["r"], cam["i"], cam["j"], strict=True))
            assert set(ids) == set(zip(rows[revised], i[revised], j[revised], strict=True))
            alternatives = {
                key: (int(a), int(b))
                for key, a, b, used in zip(ids, cam["alt_i"], cam["alt_j"], cam["switched"], strict=True)
                if used
            }
        assert len(alternatives) == 34
    kill, traded, lead = labels(rows, i, j, history[:, -1, :, 5] > 0)
    assert (kill[original] > 0).sum() == 188 and traded[original].sum() == 25
    if len(new):
        assert (kill[revised] > 0).sum() == 198 and traded[revised].sum() == 28
    with np.load(OUT / "outcomes-local.npz") as events:
        deaths = events["when"][rows]
        killers = events["who"][rows]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    assert not rays[rows, -1, i, j].any() and not rays[rows, -1, j, i].any()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    tick = np.c_[gun[rows, i, j, 0], gun[rows, j, i, 0]]
    hit = np.where((tick > 0) & (tick <= 192), tick, 0)
    first = np.where(hit > 0, hit, 999).min(1)
    success = first <= 192
    timely = success & (first >= 64)
    assert success[original].sum() == 216 and timely[original].sum() == 97
    if len(new):
        assert success[revised].sum() == 230 and timely[revised].sum() == 102
        check = pd.read_csv(OUT / "gaplanehold.csv").query("split=='maps' and model=='both'")
        np.testing.assert_allclose(check.iloc[0][["calls", "hits", "early"]].astype(float), [len(new), 230, 102])
    check = pd.read_csv(OUT / "gaplanes.csv").query(
        "split=='maps' and model=='forward' and scope=='quiet_forward' and level==0.5"
    )
    np.testing.assert_allclose(check.iloc[0][["calls", "hits", "at_least_1s"]].astype(float), [len(pick), 216, 97])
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
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[rows, -4:]
    assert gear.shape == (len(rows), 4, 10, 3)
    assert np.isin(gear[..., 0], np.arange(6)).all()
    assert fire.shape == flash.shape == (len(rows), 4, 10)
    assert not potential[np.arange(len(rows)), -1, i, j].any()
    assert not potential[np.arange(len(rows)), -1, j, i].any()
    ordering = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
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
                        item=gear[k, b, slot].tolist(),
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
        result = None
        if kill[k]:
            winner, loser = (t, c) if kill[k] == 1 else (c, t)
            result = dict(
                killer=winner, victim=loser, delay=int(lead[k]), full_window=bool(now + int(lead[k]) + 128 <= end)
            )
            if traded[k]:
                result.update(trader=int(killers[k, winner]), lag=int(deaths[k, winner] - lead[k]))
        other = None
        if (r, t, c) in alternatives:
            a, b = alternatives[(r, t, c)]
            assert (a == t) != (b == c)
            observer, enemy = (a, b) if a != t else (b, a)
            assert potential[k, -1, observer, enemy]
            hits = [int(gun[r, a, b, 0]), int(gun[r, b, a, 0])]
            other = dict(
                pair=[a, b],
                observer=observer,
                opponent=enemy,
                distance=round(float(np.linalg.norm(x[-1, a, :3] - x[-1, b, :3]))),
                height=round(float(x[-1, a, 2] - x[-1, b, 2])),
                reveal=[v if 0 < v <= 192 else 0 for v in hits],
            )
        cards.append(
            dict(
                order=int(ordering[r]),
                original=bool(original[k]),
                revised=bool(revised[k]),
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
                outcome=result,
                alternate=other,
            )
        )
    if alternatives:
        switched = [v for v in cards if v["alternate"]]
        assert sum(any(v["alternate"]["reveal"]) for v in switched) == 27
        assert sum(any(v["reveal"]) for v in switched) == 13
    # Keep series and demo order independent of future outcomes.
    cards.sort(key=lambda v: (v["order"], v["tick"]))
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    data = json.dumps(cards, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__CARDS__") == 1
    path = folder / "lanes.html"
    path.write_text(template.replace("__CARDS__", data))
    index = folder / "index.html"
    if index.exists() and "lanes.html" in index.read_text():
        index.write_text(
            index.read_text().replace("Around the corner · 332 pair forecasts", "Around the corner · Pair forecasts")
        )
    if index.exists() and "lanes.html" not in index.read_text():
        link = '<p><a href="lanes.html">Around the corner · Pair forecasts</a></p>'
        content = index.read_text()
        assert "<nav>" in content
        index.write_text(content.replace("<nav>", link + "<nav>", 1))
    print(path, len(cards), len(clocks), len(set(v["map"] for v in cards)))


if __name__ == "__main__":
    main()

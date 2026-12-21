"""Offline development spectator retakes at all 897 completed plants.

The CT forecast is the exact fusecheck16 mixed score. Opening cards use
only plant-time data. The separate local replay key contains postplant
poses, gunfire, defuse intervals and outcomes. Keep generated HTML local.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from history16 import OUT, development, load_forecasts

EXAMPLES = [(10760, 173950), (21298, 256366)]


def footprint(name):
    """Coarse overhead occupancy of navigation cells. No textures or artwork."""
    source = Path.home() / ".awpy/navs" / f"de_{name}.json"
    areas = json.loads(source.read_text())["areas"]
    cells = set()
    for info in areas.values():
        p = np.array([[a["x"], a["y"], a["z"]] for a in info["corners"]])
        height = round(p[:, 2].mean() / 64)
        xy = p[:, :2] / 32
        x0, y0 = np.floor(xy.min(0)).astype(int)
        x1, y1 = np.ceil(xy.max(0)).astype(int)
        x, y = np.mgrid[x0:x1, y0:y1].reshape(2, -1)
        dx, dy = (np.roll(xy, -1, axis=0) - xy).T
        sign = (x[:, None] + 0.5 - xy[:, 0]) * dy - (y[:, None] + 0.5 - xy[:, 1]) * dx
        use = (sign >= 0).all(1) | (sign <= 0).all(1)
        if use.any():
            cells.update((height, int(b), int(a)) for a, b in zip(x[use], y[use], strict=True))
        else:
            a, b = np.floor(xy.mean(0)).astype(int)
            cells.add((height, int(b), int(a)))
    runs = []
    for level, y, x in sorted(cells):
        if runs and runs[-1][:2] == [level, y] and runs[-1][2] + runs[-1][3] == x:
            runs[-1][3] += 1
        else:
            runs.append([level, y, x, 1])
    return runs


def states(x, e):
    """Encode 8 Hz poses plus exact changes in HP, discharge and defuse flags.

    Records are little-endian 16-bit tick, XYZ, yaw in tenths of a degree,
    HP and activity bits. Omit interior repeats of stationary poses.
    """
    sampled = np.arange(len(x)) % 8 == 0
    tracks = []
    for j in range(10):
        a = x[:, j]
        if a[0, 0] <= 0:
            tracks.append(None)
            continue
        death = np.flatnonzero(a[:, 0] <= 0)
        last = (death[0] - 1) if len(death) else len(a) - 1
        pose = np.rint(np.c_[a[:, 2:5], a[:, 5] * 10, a[:, 0], a[:, 1] + 2 * e[:, j, 4]])
        assert np.isfinite(pose).all() and np.abs(pose).max() < 32768
        changes = np.r_[False, (np.diff(pose[:, 4:], axis=0) != 0).any(1)]
        keep = sampled | changes
        keep[last] = True
        ticks = np.flatnonzero(keep[: last + 1])
        moving = np.any(np.diff(pose[ticks], axis=0) != 0, axis=1)
        t = ticks[np.r_[True, moving] | np.r_[moving, True]]
        assert t[0] == 0 and t[-1] == last
        encoded = np.column_stack([t, pose[t]]).astype("<i2")
        tracks.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
    return tracks


def recordings(d, z):
    r, t = z["r"], z["tick"]
    with np.load(OUT / "fuseclock-local.npz") as q:
        np.testing.assert_array_equal((r, t), (q["r"], q["tick"]))
        wait, end, ct, complete = [q[k] for k in ("wait", "end", "ct", "completed")]
        assert q["both"].all()
    with np.load(OUT / "fuselabel-local.npz") as q:
        np.testing.assert_array_equal((r, t), (q["r"], q["tick"]))
        first = q["first"]
    answers = [None] * len(r)
    for row, tick, marker, x, e in rounds(d):
        i = np.searchsorted(r, row)
        assert (int(r[i]), int(t[i])) == (row, tick) and answers[i] is None
        gaps = np.flatnonzero((x == 0).all((1, 2)))
        assert ((gaps > 0) & (gaps < len(x) - 1)).all() and (np.diff(gaps) > 1).all()
        x[gaps] = x[gaps - 1]
        x[gaps, :, 1] *= x[gaps + 1, :, 1]
        live = x[:, :, 0] > 0
        assert not (live[1:] & ~live[:-1]).any()
        assert len(x) == end[i] + 1
        np.testing.assert_allclose(marker, z["marker"][i])
        np.testing.assert_array_equal(x[0, :, 0], z["x"][i, -1, :, 5])
        np.testing.assert_allclose(x[0, live[0], 2:5], z["x"][i, -1, live[0], :3])
        down = (~live) & live[0]
        death = np.where(down.any(0), down.argmax(0), -1)
        np.testing.assert_array_equal(np.where(death <= 640, death, -1), first[i])
        flags = live & (x[:, :, 1] > 0)
        assert not flags[0].any() and not flags[:, :5].any()
        events = [[int(v), "down", j] for j, v in enumerate(death) if v > 0]
        starts = np.argwhere(flags[1:] & ~flags[:-1])
        assert (int(starts[0, 0]) + 1 if len(starts) else -1) == wait[i]
        if len(starts):
            assert starts[0, 1] == ct[i]
        for v, j in starts:
            events.append([int(v) + 1, "start", int(j)])
        for v, j in np.argwhere(~flags[1:] & flags[:-1]):
            if not e[v : v + 2, j, 2].any() and live[v + 1, j]:
                events.append([int(v) + 1, "stop", int(j)])
        won = not bool(d.win.iloc[row])
        assert bool(complete[i]) == bool(e[:, :, 2].any()) == won
        for v, j in np.argwhere(e[:, :, 2]):
            events.append([int(v), "defuse", int(j)])
        answers[i] = dict(
            win=won,
            end=int(end[i]),
            wait=int(wait[i]),
            who=int(ct[i]),
            events=sorted(events),
            down=death.astype(int).tolist(),
            track=states(x, e),
            missing=len(gaps),
        )
    assert all(answers)
    return answers


def cohort(d, split, z, use, answers, ref):
    r, t = z["r"][use], z["tick"][use]
    with np.load(OUT / f"fusevalue-{split}-local.npz") as q:
        np.testing.assert_array_equal((r, t), (q["r"], q["tick"]))
        lean, direct = q["win_lean_full_5"], q["win_direct_full_5"]
        mixed = (lean + direct) / 2
    with np.load(OUT / f"fuserisk-{split}-local.npz") as q:
        np.testing.assert_array_equal((r, t), (q["r"], q["tick"]))
        risk = q["full_5"]
    assert np.isfinite(mixed).all() and not risk[~z["live"][use]].any()
    cards = []
    keys = []
    for j, i in enumerate(np.flatnonzero(use)):
        f = d.iloc[r[j]]
        people = []
        for k in range(10):
            if not z["live"][i, k]:
                people.append(None)
                continue
            pose = z["x"][i, :, k]
            people.append(
                dict(
                    xyz=np.rint(pose[-1, :3]).astype(int).tolist(),
                    yaw=round(float(pose[-1, 3]), 1),
                    past=np.rint(pose[:2, :2]).astype(int).tolist(),
                    hp=int(pose[-1, 5]),
                    kit=bool(z["kit"][i, k]),
                    route=round(float(z["route"][i, -1, k])),
                    progress=round(float(z["route"][i, 0, k] - z["route"][i, -1, k])),
                    risk=round(float(risk[j, k]), 7),
                )
            )
        cards.append(
            dict(
                r=int(r[j]),
                tick=int(t[j]),
                map=f["map"],
                round=int(f["round"]),
                event=str(f.event),
                match=" vs ".join(a.replace("-", " ").upper() for a in f.pair.split("|")),
                clock=round(float(z["clock"][i]), 2),
                marker=np.rint(z["marker"][i]).astype(int).tolist(),
                p=float(mixed[j]),
                lean=float(lean[j]),
                direct=float(direct[j]),
                players=people,
            )
        )
        keys.append(answers[i])
    y = np.array([a["win"] for a in keys])
    wait = np.array([a["wait"] for a in keys])
    check = ref.query("split==@split and model=='mixed'")
    row = check.query("scope=='all'").iloc[0]
    np.testing.assert_allclose(
        [len(y), y.mean(), mixed.mean(), np.mean((mixed - y) ** 2)], [row.n, row.rate, row.forecast, row.brier]
    )
    stats = {}
    for cutoff in (50, 65, 80):
        cut = cutoff / 100
        call = mixed >= cut
        hit = call & y
        row = check.query("scope=='alert' and cut==@cut").iloc[0]
        np.testing.assert_allclose(
            [call.sum(), hit.sum(), mixed[call].mean(), np.median(wait[hit]) / 64, y.sum()],
            [row.n, row.hits, row.forecast, row.lead_to_first_attempt, row.wins],
        )
        stats[cutoff] = dict(
            n=int(call.sum()), hits=int(hit.sum()), chance=float(row.forecast), lead=float(row.lead_to_first_attempt)
        )
    return dict(cards=cards, answers=keys, calls=stats, wins=int(y.sum()))


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    ref = pd.read_csv(OUT / "fusecheck.csv")
    with np.load(OUT / "fusefield-local.npz") as field:
        z = {k: field[k] for k in ("r", "tick", "marker", "clock", "live", "x", "kit", "route")}
    assert len(z["r"]) == len(np.unique(z["r"])) == 897
    answers = recordings(d, z)
    data = {k: cohort(d, k, z, q, answers, ref) for k, q in [("maps", z["r"] < n), ("extra", z["r"] >= n)]}
    assert [len(v["cards"]) for v in data.values()] == [365, 532]
    for k, (r, t) in zip(("maps", "extra"), EXAMPLES, strict=True):
        assert any(c["r"] == r and c["tick"] == t for c in data[k]["cards"])
    areas = {m: footprint(m) for m in sorted(d["map"].unique())}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert template.count("__RETAKE_DATA__") == 1
    raw = json.dumps(dict(decks=data, areas=areas), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    dst = OUT / "dueldesk_local" / "retake.html"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(template.replace("__RETAKE_DATA__", raw), encoding="utf-8")
    print(dst, len(raw), [(k, v["calls"][65]) for k, v in data.items()])


if __name__ == "__main__":
    main()

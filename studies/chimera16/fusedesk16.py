"""Offline development spectator retakes at all 897 completed plants.

The CT forecast is the exact fusecheck16 mixed score. Opening cards use
only plant-time data. The separate local replay key contains postplant
poses, gunfire, defuse intervals, outcomes and fuseflow16 blend updates.
New threshold calls follow fusealarm16, using the first qualifying update
strictly before the first defuse flag. Withdrawal review follows the
first sampled fuseform16 all_200 signal with unchanged HP. Neither
survival nor next-round equipment selects a case. Keep HTML local.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from history16 import OUT, development, load_forecasts

EXAMPLES = [(10760, 173950), (21298, 256366)]
UPDATE_EXAMPLES = [(10420, 222882, 5), (189, 100751, 15)]
EXIT_EXAMPLES = [(6308, 212127, 3), (26120, 157136, 10)]
AGES = [3, 5, 10, 15, 20, 25, 30]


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
            ct_shots=np.argwhere(e[:, 5:, 4]),
            missing=len(gaps),
        )
    assert all(answers)
    return answers


def attach_updates(split, cards, keys):
    """Join the two-part replay identity and recheck every threshold.

    A new call needs a plant score below the cutoff. Late defuse flags,
    or absence of a flag, matter only to the extent that a flag must
    not yet have appeared. Keep all other observations in the replay.
    """
    plants = np.array([c["r"] for c in cards])
    starts = np.array([c["tick"] for c in cards])
    anchor = np.array([c["p"] for c in cards])
    first = np.array([[p["hp"] if p else 0 for p in c["players"]] for c in cards])
    end = np.array([a["end"] for a in keys])
    wait = np.array([a["wait"] for a in keys])
    win = np.array([a["win"] for a in keys])
    with np.load(OUT / "fusepulse-local.npz") as z:
        use = np.isin(z["r"], plants)
        r, tick, age = [z[k][use] for k in ("r", "tick", "age")]
        hp = z["x"][use, -1, :, 5]
    idx = np.searchsorted(plants, r)
    np.testing.assert_array_equal(r, plants[idx])
    np.testing.assert_array_equal(tick, starts[idx] + age * 64)
    np.testing.assert_array_equal(np.unique(age), AGES)
    assert len(set(zip(r, age))) == len(r)
    assert (np.lexsort((age, r)) == np.arange(len(r))).all()
    assert (tick < starts[idx] + end[idx]).all()
    with np.load(OUT / f"fuseflow-{split}-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        blend = z["blend"]
        np.testing.assert_allclose(blend, (z["direct_death_full"] + z["strength_death_full"]) / 2)
    assert ((blend >= 0) & (blend <= 1)).all()
    live = hp > 0
    same = (live == (first[idx] > 0)).all(1)
    undamaged = (hp == first[idx]).all(1)
    roster = live.reshape(-1, 2, 5).sum(2)
    assert (roster > 0).all()
    death = np.array([a["down"] for a in keys])[idx]
    np.testing.assert_array_equal(live, (first[idx] > 0) & ((death < 0) | (death > age[:, None] * 64)))
    for a in keys:
        a["updates"] = []
        a["alarms"] = {}
    for i, j in enumerate(idx):
        keys[j]["updates"].append(
            dict(
                age=int(age[i]),
                tick=int(tick[i]),
                p=float(blend[i]),
                same=bool(same[i]),
                undamaged=bool(undamaged[i]),
                ts=int(roster[i, 0]),
                cts=int(roster[i, 1]),
                hp=hp[i].astype(int).tolist(),
            )
        )
    check = pd.read_csv(OUT / "fusealarm.csv").query("split==@split and model=='blend'")
    for scope, mask in [("all", idx >= 0), ("same", same), ("undamaged", undamaged)]:
        row = check[check.scope == scope].iloc[0]
        np.testing.assert_allclose(
            [mask.sum(), len(np.unique(r[mask])), blend[mask].mean(), ((blend[mask] - win[idx[mask]]) ** 2).mean()],
            [row.n, row.rounds, row.forecast, row.brier],
        )
    before = (wait[idx] < 0) | (age * 64 < wait[idx])
    stats = {}
    for cutoff in (50, 65, 80):
        cut = cutoff / 100
        eligible = before & (anchor[idx] < cut)
        signal = np.flatnonzero(eligible & (blend >= cut))
        # Input order is (round, age), independently checked above.
        selected = signal[np.unique(r[signal], return_index=True)[1]]
        for i in selected:
            keys[idx[i]]["alarms"][cutoff] = int(age[i])
        hit = selected[win[idx[selected]]]
        lead = wait[idx[hit]] / 64 - age[hit]
        assert (lead > 0).all()
        row = check.query("scope=='new' and cut==@cut").iloc[0]
        count = len(np.unique(r[eligible]))
        np.testing.assert_allclose(
            [
                len(selected),
                len(hit),
                len(selected) - len(hit),
                count,
                blend[selected].mean(),
                same[selected].sum(),
                np.median(lead),
                (lead > 5).sum(),
            ],
            [row.n, row.hits, row["false"], row.eligible, row.forecast, row.same, row.lead, row.lead_over_five],
        )
        stats[cutoff] = dict(
            n=len(selected),
            hits=len(hit),
            eligible=count,
            chance=float(row.forecast),
            lead=float(row.lead),
            same=int(row.same),
            undamaged=int(undamaged[selected].sum()),
        )
    print(split, len(idx), "observations", len(np.unique(r)), "rounds", stats[65])
    return stats


def attach_exits(split, z, use, keys):
    """Join fuseform's motion rule separately from retrospective outcomes."""
    plants, start = z["r"][use], z["tick"][use]
    with np.load(OUT / "fusepulse-local.npz") as f:
        mask = np.isin(f["r"], plants)
        r, tick, age = [f[k][mask] for k in ("r", "tick", "age")]
        now, line = f["x"][mask, -1], f["line"][mask, -1, 5:]
    j = np.searchsorted(plants, r)
    np.testing.assert_array_equal(plants[j], r)
    np.testing.assert_array_equal(start[j] + 64 * age, tick)
    hp = z["x"][use][j, -1, :, 5]
    clean = (now[:, :, 5] == hp).all(1)
    ct = hp[:, 5:] > 0
    delta = line - z["line"][use][j, -1, 5:]
    away = np.where(ct, delta, np.inf).min(1) > 200
    candidate = np.flatnonzero(clean & away)
    first = candidate[np.unique(r[candidate], return_index=True)[1]]
    with np.load(OUT / "fuseform-flags-local.npz") as f:
        marked = f["marked"] & np.isin(f["r"], plants)
        np.testing.assert_array_equal((r[first], tick[first]), (f["r"][marked], f["tick"][marked]))
    form = pd.read_csv(OUT / "fuseform.csv")
    audit = form.query("split == @split and scope == 'first_hp' and model == 'all_200' and ref == 'flow'").iloc[0]
    eligible = len(np.unique(r[clean]))
    np.testing.assert_array_equal(
        [eligible, len(candidate), len(first), np.median(age[first])],
        [audit.eligible, audit.n, audit.rounds, audit.median_age],
    )
    # Retrieve actual outcomes only after all cases are fixed.
    carry = np.load(OUT / "fusecarry-local.npy").reshape(-1, 5, 7)
    future = {int(group[0, 0]): group for group in carry}
    assert len(future) == len(carry)
    for i in first:
        a = keys[j[i]]
        assert "exit" not in a
        slot = np.flatnonzero(ct[i])
        q = future[r[i]]
        np.testing.assert_array_equal(q[:, 0], r[i])
        np.testing.assert_array_equal(q[:, 1], np.arange(5, 10))
        np.testing.assert_array_equal(q[:, 2], q[0, 2])
        assert q[0, 2] > 0
        end = ct[i] & (np.array(a["down"])[5:] < 0)
        np.testing.assert_array_equal(end, q[:, 3])
        shots = a["ct_shots"]
        after = shots[shots[:, 0] > age[i] * 64]
        first_shot = int(after[0, 0]) if len(after) else None
        actors = (after[after[:, 0] == first_shot, 1] + 5).tolist() if len(after) else []
        assert all(k - 5 in slot for k in actors)
        players = [
            dict(
                k=int(b + 5),
                gain=round(float(delta[i, b])),
                distance=round(float(line[i, b])),
                gear=int(now[i, b + 5, 7]),
                alive=bool(end[b]),
                late=bool(q[b, 4]),
                opening=int(q[b, 5]),
            )
            for b in slot
        ]
        a["exit"] = dict(
            tick=int(tick[i]),
            age=int(age[i]),
            firstShot=first_shot,
            shooters=actors,
            openingTick=int(start[j[i]] + a["end"] + q[0, 2]),
            players=players,
        )
    for a in keys:
        del a["ct_shots"]
    rows = pd.read_csv(OUT / "fuseexit.csv").query("split == @split").set_index("scope")
    for group, minimum in [("all", 1), ("multi", 2)]:
        selected = [a for a in keys if "exit" in a and len(a["exit"]["players"]) >= minimum]
        exits = [a["exit"] for a in selected]
        people = [player for x in exits for player in x["players"]]
        checks = dict(
            n=len(exits),
            ct=len(people),
            win=sum(a["win"] for a in selected),
            tried=sum(
                any(t > a["exit"]["age"] * 64 and kind == "start" for t, kind, _ in a["events"]) for a in selected
            ),
            fired=sum(x["firstShot"] is not None for x in exits),
            alive=sum(p["alive"] for p in people),
            next_ct=len(people),
            retained=sum(p["opening"] > 2000 for p in people),
            late=sum(p["late"] for p in people),
        )
        for key, value in checks.items():
            assert rows.loc[group, key] == value, (group, key, value)
    all_cases = rows.loc["all"]
    print(split, "withdrawals", int(all_cases.n), "eligible", eligible, "next gear >2k", int(all_cases.retained))
    return dict(
        eligible=eligible,
        multi=int(rows.loc["multi", "n"]),
        **{k: int(all_cases[k]) for k in ["n", "ct", "win", "fired", "tried", "alive", "retained"]},
    )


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
    new = attach_updates(split, cards, keys)
    exits = attach_exits(split, z, use, keys)
    return dict(cards=cards, answers=keys, calls=stats, wins=int(y.sum()), new=new, exits=exits)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    ref = pd.read_csv(OUT / "fusecheck.csv")
    with np.load(OUT / "fusefield-local.npz") as field:
        z = {k: field[k] for k in ("r", "tick", "marker", "clock", "live", "x", "kit", "route", "line")}
    assert len(z["r"]) == len(np.unique(z["r"])) == 897
    answers = recordings(d, z)
    data = {k: cohort(d, k, z, q, answers, ref) for k, q in [("maps", z["r"] < n), ("extra", z["r"] >= n)]}
    assert [len(v["cards"]) for v in data.values()] == [365, 532]
    for k, (r, t) in zip(("maps", "extra"), EXAMPLES, strict=True):
        assert any(c["r"] == r and c["tick"] == t for c in data[k]["cards"])
    for r, t, age in UPDATE_EXAMPLES:
        (j,) = [i for i, c in enumerate(data["maps"]["cards"]) if (c["r"], c["tick"]) == (r, t)]
        assert data["maps"]["answers"][j]["alarms"][65] == age
    for k, (r, t, age) in zip(("maps", "extra"), EXIT_EXAMPLES, strict=True):
        (j,) = [i for i, c in enumerate(data[k]["cards"]) if (c["r"], c["tick"]) == (r, t)]
        assert data[k]["answers"][j]["exit"]["age"] == age
    areas = {m: footprint(m) for m in sorted(d["map"].unique())}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert template.count("__RETAKE_DATA__") == 1
    raw = json.dumps(dict(decks=data, areas=areas, ages=AGES), separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    dst = OUT / "dueldesk_local" / "retake.html"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(template.replace("__RETAKE_DATA__", raw), encoding="utf-8")
    print(dst, len(raw), [(k, v["calls"][65]) for k, v in data.items()])


if __name__ == "__main__":
    main()

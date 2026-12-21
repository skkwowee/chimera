"""Assemble an offline spectator desk for C4 recovery at the carrier death.

The event key is (development row, demo tick). Scores, positions and ordering
are frozen independently of the answers. Precompute first calls per round,
and check every threshold against recovercheck16. The script ships no demos,
meshes or player identities. Keep the generated development file local.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, development, load_forecasts

EXAMPLES = [(10441, 13102), (4981, 62876)]


def rounded(a):
    return np.asarray(a, dtype=float).round(2).tolist()


def cohort(split, d, mask, z, field, reference):
    r, tick, clock = (z[k][mask] for k in ("r", "tick", "clock"))
    ix = np.flatnonzero(mask)
    meta = d.iloc[r]
    rd = meta.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(OUT / f"recoveraim-{split}-local.npz") as scores:
        np.testing.assert_array_equal(scores["r"], r)
        np.testing.assert_array_equal(scores["tick"], tick)
        mass = scores["facing2"]
        p, base = 1 - mass[:, 0], 1 - scores["origin2"][:, 0]
        marker = field["marker"][mask, :2] + scores["facing"]
    assert (mass >= 0).all() and (p > 0).all()
    np.testing.assert_allclose(mass.sum(1), 1)
    active = field["live"][mask]
    assert not mass[:, 1:][~active[:, :5]].any()
    best = mass[:, 1:].argmax(1)
    cards, key = [], []
    for i, j in enumerate(ix):
        f = meta.iloc[i]
        who = int(z["who"][j])
        x = z["x"][j]
        assert not active[i, who] and x[-2, who, 5] > 0
        assert (x[:, active[i], 5] > 0).all()
        np.testing.assert_array_equal(x[-2, who, :3], field["marker"][j])
        people = []
        for k in range(10):
            if not active[i, k]:
                people.append(None)
                continue
            people.append(
                dict(
                    xyz=rounded(x[-1, k, :3]),
                    path=rounded(x[:3, k, :2]),
                    yaw=round(float(x[-1, k, 3]), 1),
                    hp=int(x[-1, k, 5]),
                    route=round(float(field["route"][j, -1, k])),
                    line=round(float(field["line"][j, -1, k])),
                    wall=bool(field["wall"][j, k, who]),
                    smoke=bool(field["smoke"][j, k, who]),
                )
            )
        cards.append(
            dict(
                r=int(r[i]),
                tick=int(tick[i]),
                clock=round(float(clock[i]), 2),
                map=f["map"].title(),
                round=int(f["round"]),
                match=" vs ".join(a.replace("-", " ").upper() for a in f.pair.split("|")),
                event=str(f.event),
                who=who,
                origin=rounded(x[-2, who, :4]),
                projected=rounded(marker[i]),
                trail=rounded(x[:2, who, :2]),
                players=people,
                best=int(best[i]),
                p=round(float(p[i]), 9),
                base=round(float(base[i]), 9),
                scores=mass[i, 1:].round(9).tolist(),
            )
        )
        wait = int(z["wait"][j])
        picker = int(z["picker"][j])
        assert (wait > 0) == (picker >= 0)
        if wait > 0:
            assert active[i, picker] and picker < 5
        key.append(
            dict(
                wait=wait,
                picker=picker,
                location=rounded(z["pickup_xyz"][j]) if wait > 0 else None,
                winner="T" if f.win else "CT",
            )
        )
    wait, picker = z["wait"][mask], z["picker"][mask]
    target = (wait > 0) & (wait <= 128)
    audit = reference.query("split==@split and model=='facing'")
    all_rows = audit.query("scope=='all'").iloc[0]
    np.testing.assert_allclose([len(ix), target.sum(), p.mean()], [all_rows.n, all_rows.events, all_rows.forecast])
    calls = {}
    for limit in (25, 40, 50):
        cutoff = limit / 100
        first = choose(rd, clock, p >= cutoff)
        first.sort()
        hits = first[target[first]]
        row = audit.query("scope=='alert' and cutoff==@cutoff").iloc[0]
        np.testing.assert_allclose(
            [
                len(first),
                len(hits),
                len(first) - len(hits),
                p[first].mean(),
                np.median(wait[hits]) / 64,
                (wait[hits] > 32).sum(),
                (best[hits] == picker[hits]).sum(),
                len(hits) / np.unique(rd[target]).size,
            ],
            [row.n, row.events, row.miss, row.forecast, row.lead, row.timely, row.named, row.coverage],
        )
        calls[limit] = dict(
            ids=first.tolist(),
            hits=int(row.events),
            named=int(row.named),
            median=float(row.lead),
            timely=int(row.timely),
            forecast=float(row.forecast),
            coverage=float(row.coverage),
        )
    return dict(cards=cards, answers=key, calls=calls, hits=int(target.sum()))


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    ref = pd.read_csv(OUT / "recovercheck.csv")
    data = {}
    with np.load(OUT / "recovergrid-local.npz") as grid, np.load(OUT / "recoverfield-local.npz") as geo:
        np.testing.assert_array_equal(grid["lags"], [64, 32, 1, 0])
        np.testing.assert_array_equal(grid["tick"], geo["tick"])
        np.testing.assert_array_equal(grid["r"], geo["r"])
        np.testing.assert_array_equal(grid["x"][:, -1, :, 5] > 0, geo["live"])
        assert len(set(zip(grid["r"], grid["tick"]))) == len(grid["r"]) == 881
        features = {k: geo[k] for k in ("line", "route", "wall", "smoke", "marker", "live")}
        records = {k: grid[k] for k in ("r", "clock", "tick", "x", "who", "wait", "picker", "pickup_xyz")}
        for name, mask in (("maps", grid["r"] < n), ("extra", grid["r"] >= n)):
            data[name] = cohort(name, d, mask, records, features, ref)
    assert [len(v["cards"]) for v in data.values()] == [377, 504]
    for r, tick in EXAMPLES:
        assert any(c["r"] == r and c["tick"] == tick for c in data["maps"]["cards"])
    source = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert source.count("__RECOVERY_DATA__") == 1
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local" / "recovery.html"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(source.replace("__RECOVERY_DATA__", payload), encoding="utf-8")
    print(dest, [(k, len(v["cards"]), v["hits"]) for k, v in data.items()])


if __name__ == "__main__":
    main()

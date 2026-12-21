"""Build the standalone development replay desk for first plant alerts.

Only preplant snapshots with both sides alive and a known carrier outside
the zone can enter the browser. Scores, ordering and distances are frozen
at the observed kill. The two featured examples are hand-picked. The
offline answer key is separate from the presentation until reveal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcornerfit16 import aggregate
from gapmarch16 import design, labels
from gapradar16 import BOUNDS
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def cache():
    with np.load(OUT / "gapradar-local.npz") as z:
        r, distance, nav, lags = (z[k] for k in ("r", "dist", "nav", "lags"))
        np.testing.assert_array_equal(lags, [128, 64, 32, 0])
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        cols = np.searchsorted(-z["lags"], -lags)
        np.testing.assert_array_equal(z["lags"][cols], lags)
        tick, x = z["tick"], z["x"][:, cols]
    with np.load(OUT / "gapcarrier-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        np.testing.assert_array_equal(tick, z["tick"])
        carrier = z["carrier"][:, -1]
        zone = z["zone"][:, -1]
    return dict(
        r=r,
        distance=distance[..., 0],
        nav=nav,
        x=x,
        tick=tick,
        carrier=carrier,
        zone=zone,
        radar=json.loads((Path.home() / ".awpy/maps/map-data.json").read_text()),
    )


def deck(split, d, t, r, info, delay, winner, table):
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    with np.load(OUT / f"gapmarchvalue-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        score = z["plant_route_next"]
        comparison = np.c_[z["plant_roster"], z["plant_route"], score]
        win = z["win_route_next"]
        scenarios = z["scenarios"][:, :, :2]
    with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
        pos = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][pos], r)
        risk = aggregate(z["r"], z["e"], z["b"], z["cues"], 10)[pos]
    np.testing.assert_allclose((risk[..., None] * scenarios).sum(1), np.c_[score, win])
    np.testing.assert_allclose(risk.sum(1), 1)
    assert (risk >= -1e-9).all() and not risk[:, 1:][~info["live"]].any()
    outside = info["known"] & ~info["zone"]
    picks = choose(rd, info["clock"], outside & (score >= 0.6))
    assert len(picks) == np.unique(rd[picks]).size
    cards, answers = [], []
    for i in picks:
        row = r[i]
        f = d.iloc[row]
        name = f["map"]
        k = np.searchsorted(table["r"], row)
        assert table["r"][k] == row
        carrier = np.flatnonzero(table["carrier"][k]).item()
        assert not table["zone"][k, carrier]
        path = table["distance"][k]
        focus = path[:, -1, carrier].argmin()
        x = table["x"][k]
        live = x[-1, :, 5] > 0
        np.testing.assert_array_equal(live, info["live"][i])
        assert live[carrier] and (x[:, live, 5] > 0).all()
        radar = table["radar"]["de_" + name]
        xy = np.stack(
            [(x[..., 0] - radar["pos_x"]) / radar["scale"], (radar["pos_y"] - x[..., 1]) / radar["scale"]],
            axis=-1,
        )
        players = []
        for j in range(10):
            if not live[j]:
                players.append(None)
                continue
            players.append(
                dict(
                    hp=x[:, j, 5].astype(int).tolist(),
                    route=np.rint(path[:, :, j]).astype(int).tolist(),
                    nav=table["nav"][k, :, :, j].tolist(),
                    pose=np.rint(np.c_[xy[:, j], x[:, j, 2:4]]).astype(int).tolist(),
                    zone=bool(table["zone"][k, j]),
                )
            )
        values = np.c_[risk[i], scenarios[i]]
        cards.append(
            dict(
                id=int(row),
                teams=" vs ".join(s.replace("-", " ").upper() for s in f.pair.split("|")),
                map=name,
                event=str(f.event),
                round=int(f["round"]),
                tick=int(table["tick"][k]),
                clock=round(float(info["clock"][i]), 2),
                kill=[int(t["killer"][row]), int(t["victim"][row])],
                players=players,
                carrier=carrier,
                near=int(focus),
                sites=BOUNDS[name],
                scores=comparison[i].round(7).tolist(),
                win=round(float(win[i]), 7),
                risk=values.round(7).tolist(),
            )
        )
        lag = t["second_tick"][row] - t["first_tick"][row]
        answers.append(
            dict(
                plant=float(delay[i]) if np.isfinite(delay[i]) else None,
                winner="T" if winner[i] else "CT",
                follow=[int(lag), int(t["second_killer"][row]), int(t["second_victim"][row])] if lag > 0 else None,
            )
        )
    summary = (
        pd.read_csv(OUT / "gapmarchcheck.csv")
        .query("metric=='alert' and split==@split and model=='route_next' and scope=='outside' and cutoff==0.6")
        .iloc[0]
    )
    hits = delay[picks][delay[picks] <= 20]
    np.testing.assert_allclose(
        [len(picks), len(hits), np.sum(hits >= 5), score[picks].mean(), np.median(hits)],
        [summary.n, summary.hits, summary.timely, summary.forecast, summary.lead_s],
    )
    assert len(picks) == (154 if split == "maps" else 166)
    return dict(
        cards=cards,
        answers=answers,
        hits=len(hits),
        lead=round(float(np.median(hits)), 2),
        timely=int(summary.timely),
        confidence=round(float(summary.forecast), 6),
        coverage=round(float(summary.coverage), 6),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, _, info = design(d, t)
    delay, win = labels(d, r, t)
    data = {}
    table = cache()
    for key, use in [("maps", r < n), ("extra", r >= n)]:
        data[key] = deck(key, d, t, r[use], {k: v[use] for k, v in info.items()}, delay[use], win[use], table)
    for row, tick in [(11863, 15169), (12373, 169462)]:
        assert any(c["id"] == row and c["tick"] == tick for c in data["maps"]["cards"])
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert template.count("__DECK__") == 1
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path = OUT / "dueldesk_local" / "march.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(template.replace("__DECK__", payload), encoding="utf-8")
    print(path, [(k, len(v["cards"]), v["hits"], v["lead"]) for k, v in data.items()])


if __name__ == "__main__":
    main()

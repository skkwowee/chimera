"""Offline replay review for the forward 100-alert policy. Development only.

The cutoff is the end of a recorded opposing kill tick. Choose the camera,
comparison target and record order from past information and held scores.
The initial case is a hand-picked illustration. Reveal later events only
on request. The self-contained local artifact includes the answer key.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gaplatecam16 import budget
from gapreplytiming16 import timeline
from history16 import OUT, development


def load():
    with np.load(OUT / "gaplivecache-local.npz") as src:
        r, lags, x, tick, fire = (src[k] for k in ("r", "lags", "x", "tick", "fire"))
    cols = (lags <= 64) & (lags % 8 == 0)
    x = x[:, cols]
    with np.load(OUT / "gapliveview-local.npz") as view:
        np.testing.assert_array_equal(view["r"], r)
        np.testing.assert_array_equal(view["lags"], lags[cols])
        obs = {k: view[k] for k in ("possible", "wall", "flash", "smoke", "step", "available")}
    with np.load(OUT / "gapcorner-local.npz") as geo:
        np.testing.assert_array_equal(geo["r"], r)
        e, a, b = geo["e"], geo["a"], geo["b"]
        # Bit m is set if either direction has a newly clear ray under
        # motion scenario m (selected player only, opponent only, both).
        opts = np.zeros((len(r), 10, 10, 2, 3), dtype=np.uint8)
        opts[e, a, b] = geo["lanes"][:, :2].astype(np.uint8) @ np.array([1, 2, 4], dtype=np.uint8)
        clear = obs["wall"][:, -1]
        np.testing.assert_array_equal(geo["blocked"], ~(clear[e, a, b] | clear[e, b, a]))
        assert not opts[clear | clear.swapaxes(1, 2)].any()
    with np.load(OUT / "gapbombclock-local.npz") as bomb:
        np.testing.assert_array_equal(bomb["r"], r)
        np.testing.assert_array_equal(bomb["tick"], tick)
        obs.update({k: bomb[k] for k in ("age", "kit", "defusing")})
    return dict(r=r, x=x, tick=tick, fire=fire, opts=opts, **obs)


def trace(k, i, cache):
    frames = cache["x"][k, :, i]
    assert (frames[:, 5] > 0).all()

    def ids(mask):
        return [np.flatnonzero(row).tolist() for row in mask]

    return dict(
        # X/Y, height, yaw, health, active clip and reload flag.
        path=np.rint(frames[:, [0, 1, 2, 3, 5, 8, 9]]).astype(int).tolist(),
        shots=cache["fire"][k, :, i].tolist(),
        steps=ids(cache["step"][k, :, :, i]) if cache["available"][k] else None,
        view=ids(cache["possible"][k, :, i]),
        smoke=ids(cache["smoke"][k, :, i] & (cache["x"][k, :, :, 5] > 0)),
        flash=(cache["flash"][k, :, i] > 0).tolist(),
    )


def deck(split, d, t, cache):
    with np.load(OUT / f"gaplatecam-{split}-local.npz") as z:
        rows, score, delay = z["r"], z["forward"], z["first_tick"]
    np.testing.assert_array_equal(delay, t["first_tick"][rows])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[rows]
    clock = d.seconds.to_numpy()[rows] + delay / 64
    chosen = budget(rd, clock, score.max(1), 100)
    assert len(np.unique(rd[chosen])) == 100
    with np.load(OUT / f"gapcornerval-{split}-local.npz") as values:
        np.testing.assert_array_equal(values["r"], rows)
        win = np.c_[values["current"], values["values"][:, 0], values["cues"]]
    assert ((win >= 0) & (win <= 1)).all()
    with np.load(OUT / f"gapobject-{split}-local.npz") as objective:
        np.testing.assert_array_equal(objective["r"], rows)
        pair = np.c_[objective["roster_actual"], objective["gear_actual"]]
    cards, answers = [], []
    for s in chosen:
        row = rows[s]
        meta = d.iloc[row]
        k = np.searchsorted(cache["r"], row)
        assert cache["r"][k] == row
        x = cache["x"][k]
        live = x[-1, :, 5] > 0
        assert not score[s, ~live].any() and live[score[s].argmax()]
        now = cache["wall"][k, -1]
        labels = meta.demo.split("-vs-", 1)
        teams = labels[0], labels[1].rsplit("-m", 1)[0]
        # Derive the displayed meeting title from the two teams, never
        # infer T/CT sides from the order of names in the demo title.
        if set(teams) != set(meta.pair.split("|")):
            teams = meta.pair.split("|")
        cards.append(
            dict(
                id=int(row),
                map=str(meta["map"]),
                teams="  vs  ".join(w.replace("-", " ").upper() for w in teams),
                round=int(meta["round"]),
                tick=int(cache["tick"][k]),
                clock=round(float(clock[s]), 2),
                planted=bool(x[-1, :, 13].max()),
                bomb=dict(
                    age=float(cache["age"][k]),
                    kit=np.flatnonzero(cache["kit"][k]).tolist(),
                    active=np.flatnonzero(cache["defusing"][k]).tolist(),
                    probs=pair[s].round(7).tolist(),
                )
                if x[-1, :, 13].max()
                else None,
                opening=[int(t["killer"][row]), int(t["victim"][row])],
                fallen=np.rint(x[-1, t["victim"][row], :3]).astype(int).tolist(),
                players=[trace(k, i, cache) if live[i] else None for i in range(10)],
                pick=int(score[s].argmax()),
                score=score[s].round(7).tolist(),
                win=win[s].round(7).tolist(),
                clear=(now | now.T).tolist(),
                lanes=cache["opts"][k].tolist(),
            )
        )
        valid = t["reply"][row] > 0
        answers.append(
            dict(
                lag=int(t["second_tick"][row] - delay[s]) if valid else None,
                actor=int(t["second_killer"][row]),
                target=int(t["second_victim"][row]),
                role=int(t["reply"][row]),
                gun=int(t["gun_tick"][row] - delay[s]) if valid and t["gun_tick"][row] else None,
                won="T" if meta.win else "CT",
            )
        )
    stats = (
        pd.read_csv(OUT / "gaplatecam.csv")
        .query("split == @split and model == 'forward' and scope == 'best100'")
        .iloc[0]
    )
    tally = [0] * 4
    for c, result in zip(cards, answers, strict=True):
        lag = result["lag"]
        if lag is not None:
            assert 0 < lag <= 128 and c["players"][result["actor"]] and c["players"][result["target"]]
        tally[3 if lag is None else 2 if lag < 64 else int(c["pick"] != result["actor"])] += 1
    np.testing.assert_array_equal(tally, stats[["hits", "wrong_late", "early", "none"]].to_numpy(int))
    return dict(cards=cards, answers=answers, tally=tally)


def main():
    d, h, _, _ = development()
    t = timeline(h)
    cache = load()
    data = {split: deck(split, d, t, cache) for split in ("maps", "extra")}
    assert len({c["id"] for group in data.values() for c in group["cards"]}) == 200
    assert any(c["id"] == 11428 for c in data["maps"]["cards"])
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path = OUT / "dueldesk_local" / "corner.html"
    path.parent.mkdir(exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert template.count("__DECK__") == 1
    path.write_text(template.replace("__DECK__", payload), encoding="utf-8")
    index = path.parent / "index.html"
    if index.exists():
        current = index.read_text(encoding="utf-8")
        if 'href="corner.html"' not in current and "<nav>" in current:
            link = '<p><a href="corner.html">Corner watch · 200 replay decisions</a></p>'
            index.write_text(current.replace("<nav>", link + "<nav>", 1), encoding="utf-8")
    print(path, [(k, v["tally"]) for k, v in data.items()])


if __name__ == "__main__":
    main()

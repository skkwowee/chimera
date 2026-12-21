"""Build the local spectator exercise. No clip, player ID or raw export in git.
Keep card order and initial camera choice independent of future outcomes.
Do not use spectator cues as player information.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapreplytiming16 import timeline
from gapvoice16 import steps
from history16 import OUT, development


def cards(split, d, h, actual):
    with np.load(OUT / f"gapreplycam-{split}-local.npz") as f:
        r = f["r"]
        prob = f["score"]
        killer = f["killer"]
        involved = f["involvement"]
        pick = f["follow_killer"]
        original = f["primary"]
    with np.load(OUT / f"gapreplymix-{split}-local.npz") as z:
        ix = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][ix], r)
        classes = z["full"][ix, 1:].reshape(-1, 2, 5).sum(1)[:, 1:]
    np.testing.assert_allclose(classes.sum(1), prob)
    np.testing.assert_allclose(killer.sum(1), prob)
    np.testing.assert_allclose(involved.sum(1), 2 * prob)
    np.testing.assert_array_equal(pick, killer.argmax(1))
    assert (prob >= 0.4).all() and not d.iloc[r].duplicated(["series", "demo", "round"]).any()
    with np.load(OUT / "demosound-local.npz") as f:
        sound = steps(h, r, f["events"][r, -4:, :, 1])
        has_sound = f["available"][r]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -4:]
        smoke = f["smoke"][r, -4:]
        flash = f["flash"][r, -4:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -4:]
    result = []
    outcomes = []
    for k, index in enumerate(r):
        x = h[index, -5:]
        players = []
        for a in range(10):
            if x[-1, a, 5] <= 0:
                assert involved[k, a] < 1e-10
                players.append(None)
                continue
            assert (x[:, a, 5] > 0).all()
            enemy = np.arange(10) // 5 != a // 5
            snapshots = []
            for b in range(4):
                visible = seen[k, b, a] & enemy
                screened = smoke[k, b, a] & enemy & (x[b + 1, :, 5] > 0)
                in_range = sound[k, b, :, a] > 0
                snapshots.append(
                    dict(
                        view=np.flatnonzero(visible).tolist(),
                        smoke=np.flatnonzero(screened).tolist(),
                        flash=bool(flash[k, b, a] > 0),
                        steps=np.flatnonzero(in_range).tolist() if has_sound[k] else None,
                        shots=int(fire[k, b, a]),
                        loss=int(x[b, a, 5] - x[b + 1, a, 5]),
                        gear=gear[k, b, a].astype(int).tolist(),
                        turn=round(float((x[b + 1, a, 3] - x[b, a, 3] + 180) % 360 - 180)),
                        move=round(float(np.linalg.norm(x[b + 1, a, :3] - x[b, a, :3]))),
                    )
                )
            players.append(
                dict(
                    hp=int(x[-1, a, 5]),
                    kill=round(float(killer[k, a]), 6),
                    both=round(float(involved[k, a]), 6),
                    log=snapshots,
                    path=np.rint(x[:, a, [0, 1, 2, 3]]).astype(int).tolist(),
                )
            )
        frame = d.iloc[index]
        result.append(
            dict(
                map=str(frame["map"]),
                round=int(frame["round"]),
                time=float(frame.seconds),
                plant=bool(x[-1, 0, 13]),
                score=round(float(prob[k]), 6),
                roles=classes[k].round(6).tolist(),
                players=players,
                pick=int(pick[k]),
                initial=int(original[k]),
            )
        )
        outcomes.append(
            {
                key: int(actual[key][index])
                for key in (
                    "first_tick",
                    "second_tick",
                    "killer",
                    "victim",
                    "reply",
                    "second_killer",
                    "second_victim",
                    "phase",
                    "gun_tick",
                )
            }
        )
    summary = pd.read_csv(OUT / "gapreplycam.csv").query("split==@split and model=='follow_killer'").iloc[0]
    caught = (actual["second_killer"][r] == pick) | (actual["second_victim"][r] == pick)
    assert (len(r), int((actual["reply"][r] > 0).sum()), int(caught.sum())) == (
        summary.calls,
        summary.events,
        summary.hits,
    )
    return dict(cards=result, answers=outcomes, caught=int(caught.sum()), events=int(summary.events))


def main():
    d, h, _, _ = development()
    actual = timeline(h)
    data = {s: cards(s, d, h, actual) for s in ["maps", "extra"]}
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    assert template.count("__CARDS__") == 1
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    path = folder / "follow.html"
    path.write_text(template.replace("__CARDS__", payload))
    index = folder / "index.html"
    if index.exists() and "follow.html" not in index.read_text():
        link = '<p><a href="follow.html">The second kill · Select a replay camera</a></p>'
        content = index.read_text()
        assert "<nav>" in content
        index.write_text(content.replace("<nav>", link + "<nav>", 1))
    print(path, [(k, len(v["cards"]), v["caught"]) for k, v in data.items()])


if __name__ == "__main__":
    main()

"""Local spectator review. First 5-point shift per development round.

Use only data at or preceding cutoff on the initial card. Rewind
the current survivors in place with the current target held fixed.
Hide outcome, round duration and subsequent plant until reveal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    with np.load(OUT / "pressaudit-local.npz") as f:
        r, p, q, stop = [f[k] for k in ("r", "old", "new", "stop")]
    assert len(r) == 234 and (np.abs(q - p) >= 0.05).all()
    assert not d.iloc[r].duplicated(["series", "demo", "round"]).any()
    with np.load(OUT / "pressgrid-local.npz") as f:
        mass = np.exp(-f["dist"][r, ..., 0].astype(float) / 1200) * f["live"][r, None, None]
        c = f["carrier"][r]
    x = h[r, -1]
    assert not x[:, :, 13].any()
    site = mass[:, :, -1, :5].sum(2).argmax(1)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1, 0].any(1)
    rivals = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    los = (np.load(OUT / "pastview-local.npz")["possible"][r, -1] & rivals).any(2)
    cards = []
    answers = []
    for i in np.argsort(-np.abs(q - p), kind="stable"):
        f = d.iloc[r[i]]
        lane = mass[i, [site[i], 1 - site[i]]]
        seen = [
            ("C4" if a else "") + (" • shot" if b else "") + (" • step" if j else "") + (" • ray" if k else "")
            for a, b, j, k in zip(c[i], shots[i], step[i], los[i], strict=True)
        ]
        tag = ("Upper" if site[i] == 0 else "Lower") if f["map"] == "nuke" else ("Left" if site[i] == 0 else "Right")
        cards.append(
            dict(
                match=" vs ".join(s.upper() for s in f.pair.split("|")),
                map=f["map"].title(),
                site=tag,
                rnd=int(f["round"]),
                sec=int(f.seconds),
                mass=lane.round(5).tolist(),
                hp=x[i, :, 5].astype(int).tolist(),
                note=[s.lstrip(" •") for s in seen],
                p=float(p[i]),
                q=float(q[i]),
            )
        )
        answers.append(
            dict(
                t=bool(f.win),
                end=round(float(stop[i]), 1),
                plant=round(float(delay[i]), 1) if np.isfinite(delay[i]) else None,
            )
        )
    won = np.array([a["t"] for a in answers])
    up = np.array([a["q"] > a["p"] for a in cards])
    assert (up == won).sum() == 143
    rows = []
    for k, mask in (("all", up | ~up), ("T", up), ("CT", ~up)):
        rows.append(
            dict(
                side=k,
                n=mask.sum(),
                won=(won[mask] == up[mask]).sum(),
                mean_change=np.mean([abs(a["q"] - a["p"]) for m, a in zip(mask, cards, strict=True) if m]),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "pressdesk.csv", index=False)
    tpl = Path(__file__).with_suffix(".html").read_text()
    assert tpl.count("__CASES__") == 1
    payload = json.dumps(dict(cards=cards, answers=answers), allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    dst = OUT / "dueldesk_local" / "pressure.html"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(tpl.replace("__CASES__", payload))
    for i in range(6):
        card = cards[i]
        print(
            i + 1,
            card["match"],
            card["map"],
            card["site"],
            card["rnd"],
            card["sec"],
            round(card["p"], 3),
            round(card["q"], 3),
            np.array(card["mass"])[:, -1].reshape(2, 2, 5).sum(2).round(2).tolist(),
            answers[i],
        )


if __name__ == "__main__":
    main()

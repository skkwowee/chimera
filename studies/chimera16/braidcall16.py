"""First preplant calls about C4 access and danger to today's carrier.

The carrier is the one at the pause, even if they later pass the bomb.
Use the same offline roster layout as strandcall. For access, proximity
is checked at the endpoint. Never report a fabricated arrival time.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from braidrate16 import path as loss_path
from braidsite16 import path
from breachgrid16 import grid
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugecall16 import slot
from strandgrid16 import grid as roster
from strandgrid16 import targets

WORDS = [
    "Other ending or position",
    "Nearby carrier with a defender nearby",
    "Nearby carrier without a nearby defender",
    "Plant",
]


def main():
    g = grid()
    r = g["r"]
    d = development()[0].iloc[r]
    f = roster()
    live = f["live"][r]
    held = f["state"][r, :, 5] > 0
    assert held.sum(1).max() == 1 and not (held & ~live).any()
    c = held.argmax(1)
    ix = np.arange(len(r))
    with np.load(path("strict")) as z:
        np.testing.assert_array_equal(z["r"], r)
        state = z["attack"]
        win = z["win_pressure"]
    with np.load(loss_path("strict")) as z:
        np.testing.assert_array_equal(z["r"], r)
        risk = z["attack_risk"]
    sec = d.seconds.to_numpy()
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    lag = targets()[r] / 64
    rows = []
    cards = []
    answers = []
    tasks = [
        (held.any(1), risk[ix, c], lag[ix, c] > 0, lag[ix, c], 0.35),
        (~g["already"], state[:, 2:].sum(1), g["state"] >= 2, None, 0.50),
        (ix >= 0, state[:, 3], g["state"] == 3, g["delay"], 0.70),
    ]
    for mode, (mask, p, y, lead, selected) in enumerate(tasks):
        for cut in [0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]:
            ids = first(mask & (p >= cut), group, sec)
            if len(ids) < 10:
                continue
            ok = ids[y[ids]]
            wait = lead[ok] if lead is not None else None
            if wait is not None:
                assert np.all((wait > 0) & (wait <= 5))
            lo, hi = bounds(y[ids], d.series.to_numpy()[ids])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(group[mask]).size,
                    n=len(ids),
                    correct=len(ok),
                    miss=len(ids) - len(ok),
                    expected=p[ids].mean(),
                    actual=y[ids].mean(),
                    low=lo,
                    high=hi,
                    median=None if wait is None or not len(wait) else np.median(wait),
                    one=None if wait is None else (wait >= 1).sum(),
                    two=None if wait is None else (wait >= 2).sum(),
                )
            )
            if cut != selected:
                continue
            for i in ids[np.argsort(-p[ids], kind="stable")]:
                row = d.iloc[i]
                current = slot(c[i]) if held[i].any() else "unassigned"
                question = [
                    f"Will {current}, the current carrier, fall in five seconds?",
                    "Will T plant or finish the window with open access?",
                    "Will T plant in five seconds?",
                ][mode]
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[i]),
                        t=int(live[i, :5].sum()),
                        ct=int(live[i, 5:].sum()),
                        named=[] if not held[i].any() else [current],
                        question=question,
                        prob=float(p[i]),
                        win=float(win[i]),
                        carrier=current,
                        state=state[i].tolist(),
                        risk=[float(a) if b else None for a, b in zip(risk[i], live[i], strict=True)],
                    )
                )
                desc = WORDS[g["state"][i]]
                if g["state"][i] == 3:
                    desc += f" +{g['delay'][i]:.2f}s"
                answers.append(
                    dict(
                        ok=bool(y[i]),
                        won=bool(row.win),
                        desc=desc,
                        lost=[[slot(k), float(lag[i, k])] for k in np.argsort(lag[i]) if lag[i, k] > 0],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "braidcall.csv", index=False)
    print(
        table.query("(mode==0 and cut==.35) or (mode==1 and cut==.5) or (mode==2 and cut==.7)")
        .round(5)
        .to_string(index=False)
    )
    for mode in range(3):
        for hit in [True, False]:
            i = next(i for i, c in enumerate(cards) if c["mode"] == mode and answers[i]["ok"] == hit)
            print(i, {k: v for k, v in cards[i].items() if k not in ["state", "risk", "question"]}, answers[i])
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "braid.html").write_text(template.replace("__DATA__", data))


if __name__ == "__main__":
    main()

"""First preplant calls about reciprocal matches in three seconds.

Show all 25 possible opposing pairs in an offline spectator grid.
A hit for a named pair requires that each person's next firearm damage
exchange be with the other. Either may deal it. Additional exchanges
are allowed. Use the earlier of any qualifying matches for double-call
lead, and the named exchange itself for the pair calls.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from edgepick16 import sides
from history16 import OUT, development
from leanwarn16 import bounds, first
from prismbalance16 import C, T, path
from prismmatch16 import read
from reticleevent16 import data
from strandgrid16 import grid


def name(k):
    return f"T{k // 5 + 1} and CT{k % 5 + 1}"


def main(source=path, model="joint", name_prefix="prism", note=""):
    g = grid()
    z = read("strict")
    r = z["r"]
    d = development()[0].iloc[r]
    t = data()
    np.testing.assert_array_equal(r, t["r"])
    with np.load(source("strict")) as f:
        np.testing.assert_array_equal(r, f["r"])
        pair = f["prob"]
        multiple = f[model][:, T + C >= 2].sum(1)
        who = f["who"]
    sec = d.seconds.to_numpy()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    pick = pair.argmax(1)
    x = np.arange(len(r))
    active = z["y"]
    a, b = sides(t["hurt"])
    delay = np.minimum(a, b) / 64
    rows = []
    cards = []
    answers = []
    for mode, mask, chosen in [(0, x >= 0, 0.25), (1, x >= 0, 0.6), (2, g["hidden"][r], 0.35)]:
        p = multiple if mode == 0 else pair.max(1)
        good = active.sum(1) >= 2 if mode == 0 else active[x, pick]
        lead = np.where(active, delay, 10).min(1) if mode == 0 else delay[x, pick]
        for cut in [0.1, 0.2, 0.25, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8]:
            u = first(mask & (p >= cut), rd, sec)
            if len(u) < 10:
                continue
            yes = u[good[u]]
            lo, hi = bounds(good[u], d.series.to_numpy()[u])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=len(np.unique(rd[mask])),
                    n=len(u),
                    correct=len(yes),
                    miss=len(u) - len(yes),
                    pred=p[u].mean(),
                    actual=good[u].mean(),
                    low=lo,
                    high=hi,
                    median=np.median(lead[yes]),
                    one=(lead[yes] >= 1).sum(),
                    two=(lead[yes] >= 2).sum(),
                )
            )
            if cut != chosen:
                continue
            for i in u[np.argsort(-p[u], kind="stable")]:
                row = d.iloc[i]
                live = g["live"][r[i]]
                prompt = (
                    "Will at least two separate pairs exchange damage?"
                    if mode == 0
                    else f"Will {name(pick[i])} be each other’s first opponent?"
                )
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[i]),
                        t=int(live[:5].sum()),
                        ct=int(live[5:].sum()),
                        question=prompt,
                        prob=float(p[i]),
                        pick=int(pick[i]),
                        pair=[float(v) if w else None for v, w in zip(pair[i], z["valid"][i], strict=True)],
                        who=who[i].tolist(),
                    )
                )
                order = np.argsort(delay[i], kind="stable")
                events = []
                for k in order[active[i, order]]:
                    arrow = "→" if a[i, k] < b[i, k] else "←" if b[i, k] < a[i, k] else "↔"
                    events.append(f"T{k // 5 + 1} {arrow} CT{k % 5 + 1} +{delay[i, k]:.2f}s")
                answers.append(dict(ok=bool(good[i]), won=bool(row.win), desc=" · ".join(events) or "No matched pair"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name_prefix}call.csv", index=False)
    print(
        df.query("(mode==0 and cut==.25) or (mode==1 and cut==.6) or (mode==2 and cut==.35)")
        .round(5)
        .to_string(index=False)
    )
    for mode in range(3):
        for good in [True, False]:
            k = next(k for k, c in enumerate(cards) if c["mode"] == mode and answers[k]["ok"] == good)
            print(k, {key: x for key, x in cards[k].items() if key not in ["pair", "who"]}, answers[k])
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    temp = Path(__file__).with_suffix(".html").read_text()
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    if note:
        temp = temp.replace("<p>Offline spectator", f"<p>{note}</p><p>Offline spectator")
    (dest / f"{name_prefix}.html").write_text(temp.replace("__DATA__", value))


if __name__ == "__main__":
    main()

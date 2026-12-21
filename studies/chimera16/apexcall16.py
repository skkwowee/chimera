"""Spectator timing review with forecasts in two mutually exclusive bins.

Compare models on each model's first call and on the same clocks.
A correct named exchange in the wrong bin is a false alarm.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from edgepick16 import sides
from history16 import OUT, development
from leanwarn16 import bounds, first
from prismcall16 import name
from prismmatch16 import read
from reticleevent16 import data
from strandgrid16 import grid


def main():
    g = grid()
    z = read("strict")
    r = z["r"]
    d = development()[0].iloc[r]
    t = data()
    np.testing.assert_array_equal(t["r"], r)
    with np.load(OUT / "apexclock-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        pair = f["fused"]
        who = f["who"][:, :, :25] / pair.clip(min=1e-35)
        models = {k: f[k] for k in ["constant", "direct", "clock", "fused"]}
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    a, b = sides(t["hurt"])
    delay = np.minimum(a, b) / 64
    active = z["y"]
    rows, cards, answers = [], [], []
    for mode, mask, j, chosen in [(0, r >= 0, 1, 0.2), (1, g["hidden"][r], 1, 0.15), (2, r >= 0, 0, 0.6)]:
        good = active & ((delay >= 1) == bool(j))
        for cut in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]:
            matched = first(mask & (pair[:, j].max(1) >= cut), rd, sec)
            for key, v in models.items():
                prob = v[:, j]
                pick = prob.argmax(1)
                own = first(mask & (prob.max(1) >= cut), rd, sec)
                for rule, u in [("own", own), ("common", matched)]:
                    if len(u) < 10:
                        continue
                    k = pick[u]
                    hit = good[u, k]
                    late = delay[u, k][hit]
                    lo, hi = bounds(hit, d.series.to_numpy()[u])
                    rows.append(
                        dict(
                            mode=mode,
                            cut=cut,
                            model=key,
                            rule=rule,
                            eligible=len(np.unique(rd[mask])),
                            n=len(u),
                            correct=hit.sum(),
                            miss=(~hit).sum(),
                            timing=(active[u, k] & ~hit).sum(),
                            pred=prob[u, k].mean(),
                            actual=hit.mean(),
                            low=lo,
                            high=hi,
                            median=np.median(late) if hit.any() else np.nan,
                            two=(late >= 2).sum(),
                        )
                    )
            if cut != chosen:
                continue
            top = pair[:, j].argmax(1)
            for i in matched[np.argsort(-pair[matched, j].max(1), kind="stable")]:
                row = d.iloc[i]
                live = g["live"][r[i]]
                k = int(top[i])
                window = "1–3 seconds" if j else "under 1 second"
                cards.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[i]),
                        t=int(live[:5].sum()),
                        ct=int(live[5:].sum()),
                        question=f"Will {name(k)} have their first exchange with each other in {window}?",
                        prob=float(pair[i, j, k]),
                        pick=k,
                        pair=[float(q) if ok else None for q, ok in zip(pair[i, j], z["valid"][i], strict=True)],
                        who=who[i, j].tolist(),
                        early=pair[i, 0].tolist(),
                        late=pair[i, 1].tolist(),
                    )
                )
                events = []
                for h in np.argsort(delay[i], kind="stable"):
                    if not active[i, h]:
                        continue
                    arrow = "→" if a[i, h] < b[i, h] else "←" if a[i, h] > b[i, h] else "↔"
                    events.append(f"T{h // 5 + 1} {arrow} CT{h % 5 + 1} +{delay[i, h]:.3f}s")
                tag = "Right pair, wrong time. " if active[i, k] and not good[i, k] else ""
                answers.append(
                    dict(ok=bool(good[i, k]), won=bool(row.win), desc=tag + (" · ".join(events) or "No matched pair"))
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apexcall.csv", index=False)
    print(
        df.query("rule=='own' and ((mode==0 and cut==.2) or (mode==1 and cut==.15) or (mode==2 and cut==.6))")
        .round(4)
        .to_string(index=False)
    )
    for success in (True, False):
        i = next(i for i, c in enumerate(cards) if c["mode"] == 0 and answers[i]["ok"] == success)
        print({k: v for k, v in cards[i].items() if not isinstance(v, list)}, answers[i])
    temp = Path(__file__).with_name("prismcall16.html").read_text()
    temp = (
        temp.replace("Two or more pairs", "1–3 seconds")
        .replace("Named pair", "1–3 seconds, blocked")
        .replace("Pair without open line", "Under 1 second")
    )
    temp = temp.replace("within three seconds", "in the selected interval").replace(
        "Three-second forecast", "Timing forecast"
    )
    temp = temp.replace(
        "Pair probability '+pct(c.pair[k])+' · If paired, ",
        "Under 1s '+pct(c.early[k])+' · 1–3s '+pct(c.late[k])+' · In the selected interval, ",
    )
    start = temp.index("Each list takes")
    end = temp.index("</p>", start)
    temp = (
        temp[:start]
        + (
            "Each list takes the first qualifying call per round. The thresholds are 20% for 1–3 seconds, "
            "15% for 1–3 seconds without an open static line, and 60% for under one second. "
            "A correct pair at the wrong time counts as a miss."
        )
        + temp[end:]
    )
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "apex.html").write_text(temp.replace("__DATA__", value))


if __name__ == "__main__":
    main()

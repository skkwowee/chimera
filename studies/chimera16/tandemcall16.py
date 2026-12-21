"""From equal numbers to a lead, or from one down to a tie or better.

First held call per round for each task and threshold. Without a
recorded plant a no-plant round end takes priority at or before 15s.
Otherwise count survivors at a timely plant or the live +15s window.
Missing checkpoints count against calls and are never used to select
the pause. The exact first observed death is retrospective only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import MASK
from history16 import OUT, development
from leanwarn16 import bounds, first
from passagegrid16 import read
from replymix16 import load
from tandemcue16 import targets
from tandemvalue16 import tactical, truth


def slot(k):
    return ("T" if k < 5 else "CT") + str(k % 5 + 1)


def main():
    d = development()[0]
    z = labels()
    t = read()
    r = z["r"]
    np.testing.assert_array_equal(r, t["r"])
    sizes = group(z["before"])
    side = sizes[:, 0] - sizes[:, 1]
    u = np.arange(len(r))
    bank = dict(pace=load("tandempace", "strict", r)["full"], direct=load("tandemdirect", "strict", r)["direct"])
    end = load("tandemgrid", "strict", r)["term"]
    out = tactical(sizes, bank, end)
    q = out["pace"]["advantage"]
    other = out["direct"]["advantage"]
    actual, ok = truth(z, u, t["win"])
    label = actual["advantage"].argmax(1)
    p = load("breachgrid", "strict", r)["pressure"] @ MASK
    win = load("passagevalue", "strict", r)["full"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    _, lag = targets(d, z)
    dt = np.minimum(np.minimum(t["delay"], 15), t["remaining"] / 64)
    stamp = lag.min(1) / 64
    final = group(z["alive"])
    rows, cases, answers = [], [], []
    for mode in [0, 1]:
        elig = np.abs(side) == mode
        pick = np.where(side < 0 if mode else q[:, 2] >= q[:, 0], 2, 0)
        prob = q[u, pick] + mode * q[:, 1]
        direct = other[u, pick] + mode * other[:, 1]
        hit = ok & ((label == pick) | ((label == 1) & (mode == 1)))
        for cut in [0.25, 0.35, 0.45, 0.5, 0.6, 0.75]:
            ids = first(elig & (prob >= cut), rd, sec)
            if len(ids) < 5:
                continue
            yes = ids[hit[ids]]
            lo, hi = bounds(hit[ids], d.series.to_numpy()[r[ids]])
            death = yes[stamp[yes] <= dt[yes]]
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(rd[elig]).size,
                    calls=len(ids),
                    hits=len(yes),
                    misses=len(ids) - len(yes),
                    missing=(~ok[ids]).sum(),
                    rate=hit[ids].mean(),
                    low=lo,
                    high=hi,
                    predicted=prob[ids].mean(),
                    direct=direct[ids].mean(),
                    median=np.median(dt[yes]),
                    end=(~z["valid"][yes]).sum(),
                    first=len(death),
                    median_first=np.median(stamp[death]) if len(death) else np.nan,
                    lead1=(stamp[death] >= 1).sum(),
                    lead5=(stamp[death] >= 5).sum(),
                    team_won=(t["win"][ids] == (pick[ids] == 2)).mean(),
                )
            )
            if cut != [0.45, 0.35][mode]:
                continue
            for j in ids[np.argsort(-prob[ids], kind="stable")]:
                row = d.iloc[r[j]]
                top = np.argsort(-p[j], kind="stable")
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        side="T" if pick[j] == 2 else "CT",
                        start=sizes[j].tolist(),
                        prob=float(prob[j]),
                        direct=float(direct[j]),
                        p=q[j].tolist(),
                        plant=float(bank["pace"][j, 1].sum()),
                        risk=[[slot(k), float(p[j, k])] for k in top if z["before"][j, k]][:4],
                    )
                )
                target = "Plant" if z["plant"][j] else "Live" if z["valid"][j] else "Round end" if ok[j] else "Missing"
                victims = [slot(k) for k in np.flatnonzero(lag[j] == lag[j].min())]
                answers.append(
                    dict(
                        ok=bool(hit[j]),
                        label=target,
                        count=final[j].tolist() if z["valid"][j] else None,
                        dt=float(dt[j]),
                        won=bool(row.win),
                        first=" and ".join(victims) if stamp[j] <= dt[j] else None,
                        at=float(stamp[j]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tandemcall.csv", index=False)
    print(df.round(5).to_string(index=False))
    for mode in [0, 1]:
        for good in [True, False]:
            j = next(j for j, c in enumerate(cases) if c["mode"] == mode and answers[j]["ok"] == good)
            print(j, cases[j], answers[j])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "tandem.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

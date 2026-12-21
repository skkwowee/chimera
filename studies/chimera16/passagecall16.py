"""First held spectator forecasts of a plant or a no-plant round end.
Evaluate fifteen seconds forward from a regular preplant pause.
Each mode selects its own first call per round.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from breachgrid16 import grid
from commitjoint16 import data
from history16 import OUT, development
from leanwarn16 import bounds, first
from passagegrid16 import read
from replymix16 import load


def main():
    d = development()[0]
    g, _ = data()
    t = grid()
    r = t["r"]
    np.testing.assert_array_equal(r, g["r"])
    q = load("breachflow", "strict", r)
    a = read()
    np.testing.assert_array_equal(a["r"], r)
    flow = load("passageflow", "strict", r)
    p = flow["full"]
    win = load("passagevalue", "strict", r)["full"]
    c = g["carrier"]
    held = c.any(1)
    count = g["live"].reshape(len(c), 2, 5).sum(2)
    travel = (g["route"] * c[:, None]).sum(2)
    sec = d.seconds.to_numpy()[r]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    cases, answers, rows = [], [], []
    state = np.maximum(a["y15"] - 1, (a["y15"] > 0).astype(int))
    end = a["remaining"] / 64
    for mode, elig in enumerate([held & ~t["already"], a["left"] > 15]):

        def select(x, mode=mode):
            return x[:, 2:].sum(1) if mode else x[:, 1]

        score = select(p)
        direct = select(flow["direct"])
        actual = (state >= 2) if mode else (state == 1)
        for cut in [0.2, 0.35, 0.5, 0.6, 0.75, 0.9]:
            ids = first(elig & (score >= cut), rd, sec)
            if len(ids) < 3:
                continue
            ok = actual[ids]
            lo, hi = bounds(ok, d.series.to_numpy()[r[ids]])
            lead = (end if mode else a["delay"])[ids[ok]]
            assert (lead <= 15).all() and (lead > 0).all()
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(rd[elig]).size,
                    positive=np.unique(rd[elig & actual]).size,
                    rounds=np.unique(rd).size,
                    n=len(ids),
                    hits=ok.sum(),
                    misses=(~ok).sum(),
                    observed=ok.mean(),
                    forecast=score[ids].mean(),
                    direct=direct[ids].mean(),
                    low=lo,
                    high=hi,
                    median=np.median(lead) if ok.any() else np.nan,
                    lead5=(lead >= 5).sum(),
                    lead10=(lead >= 10).sum(),
                    win=a["win"][ids].mean(),
                )
            )
            if cut != 0.5:
                continue
            for j in ids[np.argsort(-score[ids], kind="stable")]:
                row = d.iloc[r[j]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        p=p[j].tolist(),
                        direct=float(direct[j]),
                        slot=int(1 + c[j].argmax()) if held[j] else 0,
                        dist=round(travel[j].min()),
                        live=count[j].astype(int).tolist(),
                        open=float(q["full"][j, 2:].sum()),
                    )
                )
                dt = a["delay"][j]
                answers.append(
                    dict(
                        ok=bool(actual[j]),
                        state=int(state[j]),
                        won=bool(row.win),
                        end=float(end[j]),
                        delay=float(dt) if np.isfinite(dt) else None,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passagecall.csv", index=False)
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
    (dest / "passage.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

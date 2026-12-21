"""First held spectator call of open C4 access or plant in each round.
Rank on held probabilities only. Report the actual endpoint and eventual
plant time separately. Unobserved endpoints count against the forecast.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from breachgrid16 import MASK, grid
from commitjoint16 import data
from history16 import OUT, development
from leanwarn16 import bounds, first
from replymix16 import load


def main():
    d = development()[0]
    g, _ = data()
    t = grid()
    r = t["r"]
    np.testing.assert_array_equal(r, g["r"])
    q = load("breachflow", "strict", r)
    check = load("breachroute", "strict", r)
    np.testing.assert_allclose(q["direct"], check["full"], atol=1e-10)
    p = q["full"]
    win = load("breachvalue", "strict", r)["full"]
    loss = load("breachgrid", "strict", r)["pressure"] @ MASK
    c = g["carrier"]
    held = c.any(1)
    live = g["live"]
    count = live.reshape(len(c), 2, 5).sum(2)
    travel = (g["route"] * c[:, None]).sum(2)
    i = np.arange(len(r))
    nearest = travel.argmin(1)
    guard = 5 + np.where(live[:, 5:], g["route"][i, nearest, 5:], np.inf).argmin(1)
    assert live[i, guard].all()
    np.testing.assert_array_equal(held & (travel.min(1) <= 600), t["already"])
    sec = d.seconds.to_numpy()[r]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    cases = []
    answers = []
    rows = []
    score = p[:, 2:].sum(1)
    for mode, elig in enumerate([r >= 0, held & ~t["already"]]):
        for cut in [0.2, 0.35, 0.5, 0.6, 0.75, 0.9]:
            ids = first(elig & (score >= cut), rd, sec)
            if len(ids) < 3:
                continue
            ok = t["state"][ids] >= 2
            lo, hi = bounds(ok, d.series.to_numpy()[r[ids]])
            delay = t["delay"][ids]
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(rd[elig]).size,
                    rounds=np.unique(rd).size,
                    n=len(ids),
                    hits=ok.sum(),
                    misses=(~ok).sum(),
                    observed=ok.mean(),
                    forecast=score[ids].mean(),
                    low=lo,
                    high=hi,
                    open=(t["state"][ids] == 2).sum(),
                    plant=(delay <= 5).sum(),
                    plant15=(delay <= 15).sum(),
                    early=((delay <= 15) & (delay >= 5)).sum(),
                    guarded=(t["state"][ids] == 1).sum(),
                    missing=t["unknown"][ids].sum(),
                    win=d.win.to_numpy()[r[ids]].mean(),
                )
            )
            if cut != [0.6, 0.35][mode]:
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
                        direct=float(q["direct"][j, 2:].sum()),
                        slot=int(1 + c[j].argmax()) if held[j] else 0,
                        dist=round(travel[j].min()),
                        live=count[j].astype(int).tolist(),
                        loss=float(loss[j, guard[j]]),
                    )
                )
                dt = t["delay"][j]
                answers.append(
                    dict(
                        ok=bool(t["state"][j] >= 2),
                        state=int(t["state"][j]),
                        won=bool(row.win),
                        missing=bool(t["unknown"][j]),
                        delay=float(dt) if np.isfinite(dt) else None,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachcall.csv", index=False)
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
    (dest / "breach.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

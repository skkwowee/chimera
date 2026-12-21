"""First held calls of a plant in 15 seconds with or without a later defuse flag."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from commitjoint16 import data
from history16 import OUT, development
from leanwarn16 import bounds, first
from passagegrid16 import read
from replymix16 import load


def main():
    d = development()[0]
    g, _ = data()
    z = labels()
    t = read()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    np.testing.assert_array_equal(r, g["r"])
    plant = load("passageflow", "strict", r)["full"][:, 1]
    touch = load("anchorvalue", "strict", r)["ret"][:, 0]
    risk = load("anchorloss", "strict", r)["full"][:, 1]
    win = load("passagevalue", "strict", r)["full"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    cases, answers, rows = [], [], []
    for mode in (0, 1):
        p = plant * (touch if mode else 1 - touch)
        truth = z["plant"] & ((z["wait"] >= 0) == mode)
        for cut in (0.15, 0.25, 0.35, 0.5, 0.6, 0.75):
            ids = first(p >= cut, rd, sec)
            if len(ids) < 3:
                continue
            hit = truth[ids]
            ok = ids[hit]
            lo, hi = bounds(hit, d.series.to_numpy()[r[ids]])
            lead = t["delay"][ok]
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    n=len(ids),
                    positive=np.unique(rd[truth]).size,
                    hits=hit.sum(),
                    misses=(~hit).sum(),
                    forecast=p[ids].mean(),
                    observed=hit.mean(),
                    low=lo,
                    high=hi,
                    plant=z["plant"][ids].sum(),
                    lead5=(lead >= 5).sum(),
                    median=np.median(lead) if len(lead) else np.nan,
                    attempt=np.median(lead + z["wait"][ok]) if mode and len(lead) else np.nan,
                )
            )
            if cut != [0.5, 0.25][mode]:
                continue
            for j in ids[np.argsort(-p[ids], kind="stable")]:
                row = d.iloc[r[j]]
                c = g["carrier"][j]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        prob=float(p[j]),
                        plant=float(plant[j]),
                        touch=float(touch[j]),
                        slot=int(c.argmax()) if c.any() else -1,
                        risk=[float(v) if live else None for v, live in zip(risk[j], z["before"][j], strict=True)],
                    )
                )
                dt = t["delay"][j]
                lost = np.flatnonzero(z["before"][j] & ~z["alive"][j])
                answers.append(
                    dict(
                        ok=bool(truth[j]),
                        won=bool(row.win),
                        delay=float(dt) if z["plant"][j] else None,
                        attempt=float(dt + z["wait"][j]) if z["wait"][j] >= 0 else None,
                        loss=[("T" if k < 5 else "CT") + str(k % 5 + 1) for k in lost] if z["plant"][j] else None,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorcall.csv", index=False)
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
    (dest / "anchor.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

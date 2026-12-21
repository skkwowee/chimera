"""First named player and teammate-pair calls without selecting the future branch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from history16 import OUT, development
from leanwarn16 import bounds, first
from passagegrid16 import read
from replymix16 import load
from rostergrid16 import CHOICE, PAIR, A, B
from tandemcue16 import targets


def slot(k):
    return ("T" if k < 5 else "CT") + str(1 + k % 5)


def main():
    d = development()[0]
    z = labels()
    t = read()
    r = z["r"]
    np.testing.assert_array_equal(r, t["r"])
    n = len(r)
    u = np.arange(n)
    bank = load("rosterjoint", "strict", r)
    p = bank["path"].sum(1)
    base = bank["subset"].sum(1)
    reach = p[:, 0].sum(1)
    risk = (p @ CHOICE).reshape(n, 10)
    win = load("passagevalue", "strict", r)["full"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    _, lag = targets(d, z)
    dt = np.minimum(np.minimum(t["delay"], 15), t["remaining"] / 64)
    true_lost = z["before"] & ~z["alive"] & z["valid"][:, None]
    recorded = lag <= dt[:, None] * 64
    np.testing.assert_array_equal(recorded[z["valid"]], true_lost[z["valid"]])
    cases, answers, rows = [], [], []
    for mode, mat in enumerate([CHOICE, PAIR]):
        names = np.arange(10)[:, None] if mode == 0 else np.r_[np.c_[A, B], np.c_[A, B] + 5]
        raw = (p @ mat).reshape(n, -1)
        pick = raw.argmax(1)
        slots = names[pick]
        prob = raw.max(1)
        alt = (base @ mat).reshape(n, -1)[u, pick]
        good = true_lost[u[:, None], slots].all(1)
        eligible = z["before"][:, 0:5].sum(1) > mode
        eligible |= z["before"][:, 5:].sum(1) > mode
        for cut in [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]:
            ids = first((prob >= cut) & eligible, rd, sec)
            if len(ids) < 4:
                continue
            yes = ids[good[ids]]
            lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
            lead = lag[yes[:, None], slots[yes]].min(1) / 64
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(rd[eligible]).size,
                    calls=len(ids),
                    hits=len(yes),
                    misses=len(ids) - len(yes),
                    early_end=(~(z["cont"] | z["plant"])[ids]).sum(),
                    missing=(~z["valid"][ids] & z["cont"][ids]).sum(),
                    observed=good[ids].mean(),
                    forecast=prob[ids].mean(),
                    low=lo,
                    high=hi,
                    median=np.median(lead) if len(yes) else np.nan,
                    lead1=(lead >= 1).sum(),
                    lead3=(lead >= 3).sum(),
                )
            )
            if cut != [0.4, 0.15][mode]:
                continue
            for j in ids[np.argsort(-prob[ids], kind="stable")]:
                row = d.iloc[r[j]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        named=[slot(k) for k in slots[j]],
                        reach=float(reach[j]),
                        prob=float(prob[j]),
                        alt=float(alt[j]),
                        risk=[float(v) if live else None for v, live in zip(risk[j], z["before"][j], strict=True)],
                    )
                )
                target = (
                    "Plant"
                    if z["plant"][j]
                    else "Live"
                    if z["valid"][j]
                    else "Missing"
                    if z["cont"][j]
                    else "Round end"
                )
                answers.append(
                    dict(
                        ok=bool(good[j]),
                        label=target,
                        dt=float(dt[j]),
                        won=bool(row.win),
                        lost=[[slot(k), float(lag[j, k] / 64)] for k in np.argsort(lag[j]) if recorded[j, k]],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rostercall.csv", index=False)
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
    (dest / "roster.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

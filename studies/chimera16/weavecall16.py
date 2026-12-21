"""First exact-set forecasts, retaining all early endings and misses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugecall16 import slot
from ripplegrid16 import read
from weavebalance16 import readjust
from weavefit16 import bank, distribution
from weavegrid16 import BITS, SETS, load


def main():
    d = development()[0]
    t = read()
    r = t["r"]
    n = len(r)
    g = load(t)
    z = bank("strict", t)
    u = readjust("strict", t)
    live = g["live"]
    lag = t["lag"]
    pick = np.zeros(n, int)
    risk = np.zeros(live.shape)
    prob = np.zeros(n)
    alt = np.zeros(n)
    for k in range(0, n, 512):
        x = slice(k, k + 512)
        joint = distribution(u["matched"][x], z["terms"][x], live[x])
        free = distribution(z["plain"][x], None, live[x])
        risk[x] = joint @ SETS
        np.testing.assert_allclose(risk[x], free @ SETS, atol=1e-8, rtol=0)
        pick[x] = joint.argmax(1)
        prob[x] = joint.max(1)
        alt[x] = free[np.arange(len(free)), pick[x]]
    actual = lag <= 192
    good = actual @ BITS == pick
    size = SETS[pick].sum(1)
    cases = []
    answers = []
    rows = []
    for mode, eligible in enumerate([size == 1, size >= 2]):
        for cut in [0.1, 0.15, 0.2, 0.3, 0.45, 0.5, 0.6, 0.75]:
            ids = first(eligible & (prob >= cut), r, t["tick"])
            if len(ids) < 8:
                continue
            yes = ids[good[ids]]
            lead = lag[yes].min(1) / 64
            lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    rounds=len(np.unique(r)),
                    n=len(ids),
                    correct=len(yes),
                    miss=len(ids) - len(yes),
                    pred=prob[ids].mean(),
                    independent=alt[ids].mean(),
                    actual=good[ids].mean(),
                    lo=lo,
                    hi=hi,
                    median=np.median(lead) if len(yes) else None,
                    half=(lead >= 0.5).sum(),
                    one=(lead >= 1).sum(),
                )
            )
            if cut != [0.45, 0.2][mode]:
                continue
            for p in ids[np.argsort(-prob[ids], kind="stable")]:
                row = d.iloc[r[p]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=round(float(t["tick"][p] - t["start"][p]) / 64, 2),
                        tick=int(t["tick"][p]),
                        i=slot(t["i"][p]),
                        j=slot(t["j"][p]),
                        named=[slot(k) for k in np.flatnonzero(SETS[pick[p]])],
                        prob=float(prob[p]),
                        alt=float(alt[p]),
                        risk=[float(v) if h else None for v, h in zip(risk[p], live[p], strict=True)],
                    )
                )
                left = t["remaining"][p]
                answers.append(
                    dict(
                        ok=bool(good[p]),
                        dt=float(min(left, 192)) / 64,
                        label="Round end" if left <= 192 else "Checkpoint",
                        won=bool(row.win),
                        lost=[[slot(k), float(lag[p, k]) / 64] for k in np.argsort(lag[p]) if actual[p, k]],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "weavecall.csv", index=False)
    print(df.query("(mode==0 and cut==.45) or (mode==1 and cut==.2)").round(5).to_string(index=False))
    for mode in [0, 1]:
        for hit in [True, False]:
            p = next(k for k, c in enumerate(cases) if c["mode"] == mode and answers[k]["ok"] == hit)
            print(p, {k: v for k, v in cases[p].items() if k != "risk"}, answers[p])
    page = Path(__file__).with_suffix(".html").read_text()
    assert page.count("__DATA__") == 1
    data = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "weave.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    main()

"""Two-fight spectator forecasts. First threshold crossings only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugecall16 import slot
from ripplegrid16 import read
from ripplejoint16 import fetch


def main():
    d = development()[0]
    t = read()
    tab = fetch("strict", t)
    r = t["r"]
    tick = t["tick"]
    with np.load(OUT / "rippleaway-local.npz") as bank:
        for k in ["r", "tick", "i", "j"]:
            np.testing.assert_array_equal(bank[k], t[k])
        after = bank["after"][:, 0]
    v, s = t["pair"].T
    cases = []
    answers = []
    rows = []
    for mode in [0, 1]:
        prob = 1 - tab["away"][:, 0] if mode else tab["pair"][:, 1]
        hit = after[:, 2] >= 0 if mode else (v <= 64) & (s > 64)
        delay = after[:, 1] if mode else v
        valid = (t["count"] >= 2).all(1) if mode else r >= 0
        for cut in [0.35, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]:
            sel = first((prob >= cut) & valid, r, tick)
            if len(sel) < 8:
                continue
            yes = sel[hit[sel]]
            lo, hi = bounds(hit[sel], d.series.to_numpy()[r[sel]])
            lead = delay[yes] / 64
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=len(np.unique(r[valid])),
                    n=len(sel),
                    hits=len(yes),
                    miss=len(sel) - len(yes),
                    forecast=prob[sel].mean(),
                    actual=hit[sel].mean(),
                    lo=lo,
                    hi=hi,
                    median=np.median(lead),
                    half=(lead >= 0.5).sum(),
                    one=(lead >= 1).sum(),
                )
            )
            if cut != [0.65, 0.75][mode]:
                continue
            for k in sel[np.argsort(-prob[sel], kind="stable")]:
                row = d.iloc[r[k]]
                i, j = t["i"][k], t["j"][k]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(m.upper() for m in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=float(tick[k] - t["start"][k]) / 64,
                        tick=int(tick[k]),
                        i=slot(i),
                        j=slot(j),
                        hp=int(t["now"][k, j, 5]),
                        prob=float(prob[k]),
                        win=float(tab["both"][k]),
                        base=float(tab["direct"][k]),
                        p=tab["pair"][k].tolist(),
                        q=tab["away"][k].tolist(),
                    )
                )
                who = sorted([(v[k], j), (s[k], i)])
                text = (
                    ", ".join(f"{slot(w)} fell at +{a / 64:.2f}s" for a, w in who if a <= 64)
                    or "Both survived the first second or round end"
                )
                _, dt, side, u, l = after[k]
                desc = (
                    f"{slot(u)} killed {slot(l)} at +{dt / 64:.2f}s"
                    if side >= 0
                    else "No unique first gun loss between other players"
                )
                answers.append(dict(ok=bool(hit[k]), won=bool(row.win), focal=text, other=desc))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ripplecall.csv", index=False)
    print(df.query("(mode==0 and cut==.65) or (mode==1 and cut==.75)").round(5).to_string(index=False))
    for mode in [0, 1]:
        for ok in [True, False]:
            k = next(k for k, c in enumerate(cases) if c["mode"] == mode and answers[k]["ok"] == ok)
            print(k, {a: v for a, v in cases[k].items() if a not in ["p", "q"]}, answers[k])
    page = Path(__file__).with_suffix(".html").read_text()
    assert page.count("__DATA__") == 1
    data = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "ripple.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    main()

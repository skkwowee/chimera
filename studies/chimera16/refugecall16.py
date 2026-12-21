"""First two-second damage forecasts per round, only at the +32 pause."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugefight16 import risk
from refugegrid16 import read
from refugeline16 import lines


def slot(k):
    return ("T" if k < 5 else "CT") + str(1 + k % 5)


def main():
    d = development()[0]
    z = read()
    f = lines()
    t = risk(z, f, 32)
    ix = t["ix"]
    k = t["k"]
    r = z["r"][ix]
    tick = z["tick"][ix] + 32
    old = np.flatnonzero(z["off"] == -1)[0]
    with np.load(OUT / "refugemodel-local.npz") as tab:
        bank = dict(tab)
    for key, y in [("ix", ix), ("r", r)]:
        np.testing.assert_array_equal(bank[key], y)
    rows = []
    cases = []
    answers = []
    for mode, task in enumerate(["repeat", "reply"]):
        prob = bank[task + "_line"]
        alt = bank[task + "_moves"]
        lag = t[task]
        good = lag <= 128
        for cut in [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            ids = first(prob >= cut, r, tick)
            if len(ids) < 5:
                continue
            yes = ids[good[ids]]
            lead = lag[yes] / 64
            lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
            rows.append(
                dict(
                    task=task,
                    cut=cut,
                    eligible=len(np.unique(r)),
                    n=len(ids),
                    correct=len(yes),
                    miss=len(ids) - len(yes),
                    pred=prob[ids].mean(),
                    rate=good[ids].mean(),
                    lo=lo,
                    hi=hi,
                    median=np.median(lead) if len(lead) else None,
                    half=(lead >= 0.5).sum(),
                    one=(lead >= 1).sum(),
                )
            )
            if cut != 0.5:
                continue
            for p in ids[np.argsort(-prob[ids], kind="stable")]:
                u = ix[p]
                row = d.iloc[r[p]]
                i, j = z["i"][u], z["j"][u]
                now = z["x"][u, k]
                then = z["x"][u, old]
                h = [i, j]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=float(tick[p] - z["start"][u]) / 64,
                        tick=int(tick[p]),
                        i=slot(i),
                        j=slot(j),
                        hp0=then[h, 5].astype(int).tolist(),
                        hp=now[h, 5].astype(int).tolist(),
                        move=np.rint(np.linalg.norm(now[h, :3] - then[h, :3], axis=1)).astype(int).tolist(),
                        alive=(now[:, 5].reshape(2, 5) > 0).sum(1).tolist(),
                        prob=float(prob[p]),
                        alt=float(alt[p]),
                        before=int(f["forward"][u, old]),
                        now=int(f["forward"][u, k]),
                        body=int(f["body"][u, k]),
                        gun=int(f["gun"][u, k]),
                    )
                )
                answers.append(
                    dict(ok=bool(good[p]), repeat=int(t["repeat"][p]), reply=int(t["reply"][p]), won=bool(row.win))
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "refugecall.csv", index=False)
    print(table.query("cut==.5").round(5).to_string(index=False))
    for mode in [0, 1]:
        for hit in [True, False]:
            p = next(p for p, c in enumerate(cases) if c["mode"] == mode and answers[p]["ok"] == hit)
            print(p, cases[p], answers[p])
    page = Path(__file__).with_suffix(".html").read_text()
    assert page.count("__DATA__") == 1
    data = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "refuge.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    main()

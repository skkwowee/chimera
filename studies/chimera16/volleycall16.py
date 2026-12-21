"""Replay warnings for the same side securing both first gun kills.

For the early drill use a timing estimate of any two kills separated
from the cutoff by at least one second, multiplied by the conditional
side distribution given two. This assumes timing and side are independent
conditional on cutoff features and two kills. Evaluate this assumption
at the selected clocks. Never condition picks on held future events.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first
from volleygrid16 import RUN, SECOND, read
from volleyjoint16 import RUNS


def main():
    d = development()[0]
    t = read()
    r = t["r"]

    def load(name, *keys):
        with np.load(OUT / f"volley{name}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            return [f[k] for k in keys]

    p, two = load("joint-strict", "full", "two")
    (win,) = load("value-strict", "named")
    (prior,) = load("path", "ahead")
    (direct,) = load("direct-strict", "direct")
    mass = p[:, 3:].sum(1)
    proba = (p @ RUNS)[:, 1:]
    side = proba.argmax(1)
    ix = np.arange(len(r))
    odds = proba.max(1)
    early = odds * prior[:, 0] / mass.clip(min=1e-9)
    assert (early <= 1).all()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    calls = [
        (mode, cut, x, first(x >= cut, rd, sec))
        for mode, x, cuts in [(0, odds, [0.1, 0.2, 0.3]), (1, early, [0.05, 0.1, 0.15])]
        for cut in cuts
    ]
    # Pick the maximum mass ordered path for each side, independently of labels.
    chosen = np.full((len(r), 2), -1)
    path = np.zeros(len(r))
    for team in (0, 1):
        rows = np.flatnonzero(side == team)
        a, b = np.where(RUN & (I[:, None] // 5 == team))
        q = two[rows][:, a, b]
        pick = q.argmax(1)
        chosen[rows] = np.c_[a[pick], SECOND[a[pick], b[pick]]]
        path[rows] = q.max(1)
        np.testing.assert_allclose(q.sum(1), odds[rows], atol=1e-6)
    k, l = t["k"], t["l"]
    truth = (l >= 0) & (I[k] // 5 == I[l] // 5) & ~t["last"]
    success = truth & (side == I[k] // 5)
    exact = (chosen[:, 0] == k) & (chosen[:, 1] == l) & ~t["alt"]
    assert success[exact].all()
    base = truth & (((direct @ RUNS)[:, 1:]).argmax(1) == I[k] // 5)
    timely = t["lead"] >= 64
    cases = []
    answers = []
    rows = []
    for mode, cut, x, ids in calls:
        valid = timely if mode else ix >= 0
        got = success[ids] & valid[ids]
        low, high = bounds(got, d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                mode=["all", "early"][mode],
                cut=cut,
                rounds=np.unique(rd).size,
                n=len(ids),
                hit=got.sum(),
                miss=(~got).sum(),
                same_clock_direct=(base[ids] & valid[ids]).sum(),
                forecast=x[ids].mean(),
                rate=got.mean(),
                low=low,
                high=high,
                side=success[ids].sum(),
                exact=(exact[ids] & valid[ids]).sum(),
                early=(success[ids] & timely[ids]).sum(),
                lead=np.median(t["lead"][ids][got]) / 64,
                no_kill=(k[ids] < 0).sum(),
                single=((k[ids] >= 0) & (l[ids] < 0)).sum(),
                ties=t["last"][ids].sum(),
            )
        )
        if cut != [0.2, 0.1][mode]:
            continue
        for j in ids[np.argsort(-x[ids], kind="stable")]:
            row = d.iloc[r[j]]
            a, b = chosen[j]
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(z.upper() for z in row.pair.split("|")),
                    map=row["map"].title(),
                    rnd=int(row["round"]),
                    sec=int(sec[j]),
                    side=int(side[j]),
                    odds=float(x[j]),
                    win=float(win[j]),
                    p=p[j].tolist(),
                    chosen=[int(I[a]), int(J[a]), int(I[b]), int(J[b])],
                    path=float(path[j]),
                )
            )
            kills = [
                [int(I[v]), int(J[v]), int(tick)] for v, tick in [(k[j], t["lead"][j]), (l[j], t["time"][j])] if v >= 0
            ]
            answers.append(
                dict(ok=bool(success[j] and valid[j]), won=bool(row.win), kills=kills, tied=bool(t["last"][j]))
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleycall.csv", index=False)
    print(df.round(5).to_string(index=False))
    for mode in (0, 1):
        for good in (True, False):
            i = next(k for k, c in enumerate(cases) if c["mode"] == mode and answers[k]["ok"] == good)
            print(i, {a: b for a, b in cases[i].items() if a != "p"}, answers[i])
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    assert template.count("__DATA__") == 1
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "volley.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

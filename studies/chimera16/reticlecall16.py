"""First five-second duel alerts and separate fire, damage and kill calls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first
from reticleevent16 import data
from volleygrid16 import read


def main():
    d, h, _, _ = development()
    t = data()
    grid = read()
    r = t["r"]

    def get(name, *keys):
        with np.load(OUT / f"reticle{name}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            return [f[k] for k in keys]

    p, old = get("dir-strict", "full", "base")
    (win,) = get("value-strict", "full")
    fire, hit, kill = get("chain", "fire", "hit", "kill")
    (delay,) = get("board", "delay")
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    pair = sum(sides(p[:, :50]))
    k = pair.argmax(1)
    i = np.arange(len(r))
    confidence = pair[i, k]
    a, b = I[k], J[k]
    left = kill[i, k] >= 0.5
    edge = np.where(left, k, b * 5 + a)
    prior = np.where(old[i, k] >= old[i, b * 5 + a], k, b * 5 + a)
    conflict = (fire[i, k] >= 0.5) != left
    calls = [
        (j, threshold, first(mask & (confidence >= threshold), rd, sec))
        for j, mask in enumerate([r >= 0, conflict])
        for threshold in [0.2, 0.3, 0.5]
    ]
    # Use fractional credit for tied first deaths in an additional score.
    correct = grid["edge"][i, edge] > 0
    base = grid["edge"][i, prior] > 0
    rows = []
    cases = []
    answers = []
    for mode, cut, ids in calls:
        ok = correct[ids]
        ticks = t["lead"][ids]
        low, high = bounds(ok, d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                mode=["all", "conflict"][mode],
                cut=cut,
                rounds=np.unique(rd).size,
                n=len(ids),
                hits=ok.sum(),
                misses=(~ok).sum(),
                fractional=grid["edge"][ids, edge[ids]].sum(),
                prior=base[ids].sum(),
                forecast=p[ids, edge[ids]].mean(),
                observed=ok.mean(),
                low=low,
                high=high,
                early=(ok & (ticks >= 64)).sum(),
                lead=np.median(ticks[ok]) / 64,
            )
        )
        if cut != 0.3:
            continue
        for j in ids[np.argsort(-p[ids, edge[ids]], kind="stable")]:
            row = d.iloc[r[j]]
            duel = [a[j], b[j]]
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(v.upper() for v in row.pair.split("|")),
                    map=row["map"].title(),
                    rnd=int(row["round"]),
                    sec=int(sec[j]),
                    pair=[int(v) for v in duel],
                    win=float(win[j]),
                    odds=float(confidence[j]),
                    score=float(p[j, edge[j]]),
                    hp=h[r[j], -1, duel, 5].astype(int).tolist(),
                    wait=delay[j, duel].round(1).tolist(),
                    pred=[float(q[j, k[j]]) for q in [fire, hit, kill]],
                )
            )
            links = np.flatnonzero(grid["edge"][j])
            answers.append(
                dict(
                    ok=bool(correct[j]),
                    won=bool(row.win),
                    kills=[[int(I[q]), int(J[q])] for q in links],
                    tick=int(t["lead"][j]),
                    shot=t["shots"][j, duel].tolist(),
                    damage=t["hurt"][j, [k[j], 5 * b[j] + a[j]]].tolist(),
                )
            )
    df = pd.DataFrame(rows)
    print(df.round(5).to_string(index=False))
    df.to_csv(OUT / "reticlecall.csv", index=False)
    for mode in (0, 1):
        for good in (True, False):
            j = next(j for j, c in enumerate(cases) if c["mode"] == mode and answers[j]["ok"] == good)
            print(j, cases[j], answers[j])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "reticle.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

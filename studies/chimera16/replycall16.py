"""First spectator call per pattern and round. All preplant clocks qualify.
Score ordered names separately from the broader trade or repeat pattern.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first
from volleygrid16 import SAME, SECOND, TRADE, read


def main():
    d = development()[0]
    t = read()
    r = t["r"]
    with np.load(OUT / "replymix-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        p = f["full"]
        two = f["two"]
    with np.load(OUT / "replyscale-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        win = f["pressure"]
    probs = np.stack(
        [p[:, 7:9].sum(1), p[:, 3:5].sum(1), p[:, [5, 6, 9, 10]].sum(1), p[:, 1:3].sum(1), p[:, 0]], axis=1
    )
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    rows = []
    cases = []
    answers = []
    for mode, mask in enumerate([TRADE, SAME]):
        a, b = np.where(mask)
        pick = two[:, a, b].argmax(1)
        k = a[pick]
        l = SECOND[k, b[pick]]
        exact = two[np.arange(len(r)), k, b[pick]]
        score = probs[:, mode]
        np.testing.assert_allclose(score, two[:, a, b].sum(1), atol=1e-6)
        for cut in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
            ids = first(score >= cut, rd, sec)
            if len(ids) == 0:
                continue
            u, v = t["k"][ids], t["l"][ids]
            good = (v >= 0) & (I[u] == (J[v] if mode == 0 else I[v]))
            right = (u == k[ids]) & (v == l[ids])
            assert not (right & ~good).any()
            low, high = bounds(good, d.series.to_numpy()[r[ids]])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    n=len(ids),
                    rounds=np.unique(rd).size,
                    hits=good.sum(),
                    misses=(~good).sum(),
                    forecast=score[ids].mean(),
                    observed=good.mean(),
                    low=low,
                    high=high,
                    exact=right.sum(),
                    predicted_exact=exact[ids].mean(),
                    before_first=(good & (t["lead"][ids] >= 64)).sum(),
                    before_second=(good & (t["time"][ids] >= 64)).sum(),
                    none=(u < 0).sum(),
                    single=((u >= 0) & (v < 0)).sum(),
                    tied=(t["alt"][ids] | t["last"][ids]).sum(),
                )
            )
            if cut != 0.15:
                continue
            for loc in np.argsort(-score[ids], kind="stable"):
                j = ids[loc]
                row = d.iloc[r[j]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        score=float(score[j]),
                        exact=float(exact[j]),
                        probs=probs[j].tolist(),
                        picks=[[int(I[z]), int(J[z])] for z in [k[j], l[j]]],
                    )
                )
                answers.append(
                    dict(
                        ok=bool(good[loc]),
                        won=bool(row.win),
                        kills=[
                            [int(I[q]), int(J[q]), int(t[key][j])]
                            for q, key in [(u[loc], "lead"), (v[loc], "time")]
                            if q >= 0
                        ],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replycall.csv", index=False)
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
    (dest / "reply.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

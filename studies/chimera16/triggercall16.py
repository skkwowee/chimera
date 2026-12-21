"""Can the first named gun-kill call leave a second to review?

Forecast every name and window at the pause. For each threshold retain
only the first crossing in a round. A same-tick match counts as a hit,
with split credit also reported. Compare both the previous forecast
and the pooled model at the same clock, without moving the threshold.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first
from volleygrid16 import read


def main():
    d = development()[0]
    t = read()
    r = t["r"]
    with np.load(OUT / "triggerjoint-strict-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        time, old, pooled, win = [z[k] for k in ("time", "old", "pooled", "win")]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    rows = []
    cases = []
    answers = []
    for mode in (0, 1):
        p = time[:, 2 * mode :].sum(1)
        top = p.argmax(1)
        for cut in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
            ids = first(p.max(1) >= cut, rd, sec)
            if not len(ids):
                continue
            ticks = t["lead"][ids]
            eligible = ticks >= 64 * mode
            credit = t["edge"][ids, top[ids]]
            ok = (credit > 0) & eligible
            soon = (credit > 0) & ~eligible
            lo, hi = bounds(ok, d.series.to_numpy()[r[ids]])

            def correct(q, ids=ids, eligible=eligible):
                return ((t["edge"][ids, q[ids, :50].argmax(1)] > 0) & eligible).sum()

            total = np.unique(rd).size
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    n=len(ids),
                    rounds=total,
                    coverage=len(ids) / total,
                    hits=ok.sum(),
                    misses=(~ok).sum(),
                    fractional=credit @ eligible,
                    prior=correct(old),
                    pooled=correct(pooled),
                    soon=soon.sum(),
                    no_kill=(ticks > 320).sum(),
                    forecast=p[ids, top[ids]].mean(),
                    observed=ok.mean(),
                    low=lo,
                    high=hi,
                    lead=np.median(ticks[ok]) / 64 if ok.any() else np.nan,
                    early=(ok & (ticks >= 64)).sum(),
                )
            )
            if cut != [0.2, 0.1][mode]:
                continue
            for l in np.argsort(-p[ids, top[ids]], kind="stable"):
                j = ids[l]
                row = d.iloc[r[j]]
                k = top[j]
                a, b = int(I[k]), int(J[k])
                pred = time[j, [0, 1, 2, 3]][:, [k, b * 5 + a % 5]].T
                np.testing.assert_allclose(pred[0, 2 * mode :].sum(), p[j, k])
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(v.upper() for v in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[j]),
                        win=float(win[j]),
                        a=a,
                        b=b,
                        none=float(1 - time[j].sum()),
                        score=float(p[j, k]),
                        pred=pred.tolist(),
                    )
                )
                answers.append(
                    dict(
                        ok=bool(ok[l]),
                        soon=bool(soon[l]),
                        won=bool(row.win),
                        kills=[[int(I[q]), int(J[q])] for q in np.flatnonzero(t["edge"][j])],
                        tick=int(ticks[l]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "triggercall.csv", index=False)
    print(df.round(5).to_string(index=False))
    for mode in (0, 1):
        for good in (True, False):
            j = next(j for j, c in enumerate(cases) if c["mode"] == mode and answers[j]["ok"] == good)
            print(j, cases[j], answers[j])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "trigger.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

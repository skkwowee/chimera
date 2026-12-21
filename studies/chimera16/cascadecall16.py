"""Offline spectator drill for two disjoint fights. No outcome sorts calls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cascadepath16 import labels
from cascadepick16 import A, B
from history16 import OUT, development
from leanwarn16 import bounds, first


def main():
    d, h, _, _ = development()
    with np.load(OUT / "cascadepick-local.npz") as f:
        r = f["r"]
        p = f["event"]
        q = f["full"]
        baseline = f["first"].argmax(1)
    choice = q.argmax(1)
    score = p * q.max(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    with np.load(OUT / "cascadevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        win = f["full"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        state = f["state"]
        cue = f["cue"]
    ids = first(p >= 0.2, rd, sec)
    y, t = labels(d, h, r)
    members = t["pair"].reshape(len(r), 2, 2)
    actual = np.sort(members.min(2) * 5 + members.max(2) - 5, axis=1)

    def correct(key):
        return y["separate"] & (actual[:, 0] == A[key]) & (actual[:, 1] == B[key])

    ok = correct(choice)
    rows = []
    for name, mask in dict(all=r >= 0, conflict=choice != baseline, likely=score >= 0.3, low=score < 0.1).items():
        use = ids[mask[ids]]
        hit = ok[use]
        lead = t["lead"][use]
        low, high = bounds(hit, d.series.to_numpy()[r[use]])
        rows.append(
            dict(
                scope=name,
                rounds=np.unique(rd).size,
                calls=len(use),
                both=hit.sum(),
                misses=(~hit).sum(),
                first_model=correct(baseline)[use].sum(),
                event=y["separate"][use].sum(),
                expected=p[use].mean(),
                forecast=score[use].mean(),
                rate=hit.mean(),
                low=low,
                high=high,
                early=(hit & (lead >= 64)).sum(),
                median_first=np.median(lead[hit]) / 64,
                median_second=np.median(t["time"][use][hit]) / 64,
            )
        )
    df = pd.DataFrame(rows)
    print(df.round(5).to_string(index=False))
    df.to_csv(OUT / "cascadecall.csv", index=False)
    cases = []
    answers = []

    def pairs(k):
        return [[int(u // 5), int(u % 5 + 5)] for u in (A[k], B[k])]

    for i in ids[np.argsort(-score[ids], kind="stable")]:
        row = d.iloc[r[i]]
        geom = h[r[i], -1]
        pos = geom[:, [0, 1, 3, 5]].round(1).tolist()
        picks = pairs(choice[i])
        link = []
        for u, v in picks:
            a, b = 5 * u + v % 5, 5 * v + u
            link.append(
                [
                    int(bool(w))
                    for w in [
                        state[i, a, 9],
                        state[i, b, 9],
                        cue[i, a, 8],
                        cue[i, b, 8],
                        state[i, a, 15],
                        state[i, a, 24],
                        state[i, b, 24],
                        cue[i, a, 0],
                        cue[i, b, 0],
                    ]
                ]
            )
        cases.append(
            dict(
                match=" vs ".join(s.upper() for s in row.pair.split("|")),
                map=row["map"].title(),
                rnd=int(row["round"]),
                sec=int(sec[i]),
                pos=pos,
                picks=picks,
                link=link,
                ref=pairs(baseline[i]),
                conflict=bool(choice[i] != baseline[i]),
                event=float(p[i]),
                chance=float(score[i]),
                win=float(win[i]),
            )
        )
        kills = [
            [int(u), int(v), int(tick)]
            for (u, v), tick in zip(members[i], [t["lead"][i], t["time"][i]], strict=True)
            if tick <= 320
        ]
        answers.append(dict(ok=bool(ok[i]), won=bool(row.win), kills=kills, tie=bool(t["tied"][i])))
    for conflict in (False, True):
        for hit in (True, False):
            j = next(j for j, c in enumerate(cases) if (c["conflict"] or not conflict) and answers[j]["ok"] == hit)
            print(j, {k: v for k, v in cases[j].items() if k != "pos"}, answers[j])
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "twolanes.html").write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()

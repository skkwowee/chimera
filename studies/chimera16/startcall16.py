"""First spectator calls for two slow named players or a five-second approach.

For pairs, select highest probability in a clock then break ties in
slot order. Keep the first qualifying cutoff in each round. Score it once.
At a five-second call separate an approach already underway from one
before the threshold on current progress. Prior progress is only a proxy.
The local viewer keeps realized movement in a separate reveal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data, decode, labels
from history16 import OUT, development
from leanwarn16 import bounds, first
from stagekit16 import kit
from startfocus16 import read, views


def main():
    d, h, _, _ = development()
    g, t = data()
    r = t["r"]
    z = read()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    series = d.series.to_numpy()[r]
    item = kit(g)[0]
    sharp = views(g, h)[0][:, :, 6] > 0
    with np.load(OUT / "startwave-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        group = {k: decode(f[k]) for k in ("stage", "now")}
    with np.load(OUT / "startatlas-local.npz") as f:
        fraction = f["area"].reshape(len(r), 10, 3, 3)[:, :, :, 0].mean(2)
    rows = []
    cases = []
    answers = []
    for side in (0, 1):
        with np.load(OUT / f"startpair-{side}-local.npz") as f:
            i, j, k, y, dist, p, q = [f[name] for name in ("i", "j", "k", "both", "dist", "view", "full")]
        # Product and conditional are separate models, both evaluated on
        # all unordered pairs. No future outcomes define the choice.
        for name, score in [("conditional", p), ("independent", q)]:
            order = np.lexsort((k, j, -score, i))
            top = order[np.unique(i[order], return_index=True)[1]]
            for cut in [0.15, 0.25, 0.35, 0.5]:
                a = top[first(score[top] >= cut, rd[i[top]], sec[i[top]])]
                if not len(a):
                    continue
                u = i[a]
                hits = y[a]
                end = z["first"][u, j[a]]
                other = z["first"][u, k[a]]
                both_time = np.maximum(end, other)[hits] / 2
                lo, hi = bounds(hits, series[u])
                rows.append(
                    dict(
                        task="start",
                        side=["T", "CT"][side],
                        model=name,
                        cut=cut,
                        scope="all",
                        n=len(a),
                        rounds=np.unique(rd[i]).size,
                        hits=hits.sum(),
                        misses=(~hits).sum(),
                        mean=score[a].mean(),
                        rate=hits.mean(),
                        low=lo,
                        high=hi,
                        near=(dist[a] <= 700).sum(),
                        by_one=(both_time <= 1).sum(),
                        median=np.median(both_time) if hits.any() else None,
                        within_half=(hits & (abs(end - other) <= 1)).sum(),
                        pair_site=(hits & t["aim"][u, j[a]] & t["aim"][u, k[a]]).sum(),
                    )
                )
                if cut != 0.25 or name != "conditional":
                    continue
                for c in a[np.argsort(-score[a], kind="stable")]:
                    idx = i[c]
                    row = d.iloc[r[idx]]
                    pair = [int(j[c]), int(k[c])]
                    where = (["upper", "lower"] if row["map"] == "nuke" else ["left", "right"])[t["site"][idx]]
                    cases.append(
                        dict(
                            side=side,
                            match=" vs ".join(x.upper() for x in row.pair.split("|")),
                            map=row["map"].title(),
                            rnd=int(row["round"]),
                            sec=int(sec[idx]),
                            pair=pair,
                            dist=round(float(dist[c])),
                            p=float(p[c]),
                            q=float(q[c]),
                            where=where,
                            group=group["now"][idx].tolist(),
                            base=group["stage"][idx].tolist(),
                            slots=[
                                dict(
                                    live=bool(g["live"][idx, b]),
                                    ready=bool(z["slow"][idx, b]),
                                    knife=bool(item[idx, b, 5]),
                                    loss=bool(item[idx, b, 8:].any()),
                                    turn=bool(sharp[idx, b]),
                                    fraction=round(float(fraction[idx, b] * 100)),
                                    step=round(float(g["stride"][idx, -2:, b].sum() * 125)),
                                )
                                for b in range(10)
                            ],
                        )
                    )
                    answers.append(
                        dict(
                            hit=bool(y[c]),
                            linked=bool(z["ok"][idx]),
                            won=bool(row.win),
                            early=z["first"][idx].tolist(),
                            movers=np.flatnonzero(t["aim"][idx]).tolist(),
                        )
                    )
        sl = slice(side * 5, side * 5 + 5)
        ongoing = ((g["step"][:, 0, -1] > 0.25) & g["live"])[:, sl].sum(1) >= (2 - side)
        for key, prob in group.items():
            for cut in [0.35, 0.5, 0.65]:
                for scope, mask in [("all", r >= 0), ("early", ~ongoing)]:
                    u = first(mask & (prob[:, side] >= cut), rd, sec)
                    if not len(u):
                        continue
                    hits = labels(t)[u, side]
                    lo, hi = bounds(hits, series[u])
                    rows.append(
                        dict(
                            task="approach",
                            side=["T", "CT"][side],
                            model=key,
                            cut=cut,
                            scope=scope,
                            n=len(u),
                            rounds=np.unique(rd[mask]).size,
                            hits=hits.sum(),
                            misses=(~hits).sum(),
                            mean=prob[u, side].mean(),
                            rate=hits.mean(),
                            low=lo,
                            high=hi,
                            ongoing=ongoing[u].sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "startcall.csv", index=False)
    for side in (0, 1):
        for hit in (True, False):
            a = next(l for l, c in enumerate(cases) if c["side"] == side and answers[l]["hit"] == hit)
            print({k: v for k, v in cases[a].items() if k != "slots"}, answers[a])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__PAIR__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    out = OUT / "dueldesk_local"
    out.mkdir(exist_ok=True)
    (out / "paired.html").write_text(template.replace("__PAIR__", payload))


if __name__ == "__main__":
    main()

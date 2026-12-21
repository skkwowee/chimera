"""Spectator replay drill for an early, large displacement by one slot.

One call per round and side. Pick the largest probability at a tied
clock and then the lower slot. Lead is measured only among hits, from
the cutoff until the first 100 units of 3D displacement in half-second
samples. Missing/dead endpoints fail the 300-unit rule.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from leanwarn16 import bounds
from stagekit16 import data, kit


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    now, _ = kit(g)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    cases = []
    answers = []
    for side in (0, 1):
        with np.load(OUT / f"stagelaunch-{side}-local.npz") as f:
            i, j, p, q, y, aim = (f[k] for k in ("i", "j", "run", "base_run", "moved", "aim"))
        key = r[i]
        group = rd[key]
        sec = d.seconds.to_numpy()[key]
        slot = now[i, j]
        for model, score in [("items", p), ("base", q)]:
            for cut in (0.4, 0.5, 0.6):
                ids = np.flatnonzero(score >= cut)
                ix = ids[np.lexsort((j[ids], -score[ids], sec[ids], group[ids]))]
                calls = ix[np.unique(group[ix], return_index=True)[1]]
                for pool, m in [("all", key >= 0), ("core", key < n), ("extra", key >= n)]:
                    a = calls[m[calls]]
                    if not len(a):
                        continue
                    b = a[y[a]]
                    after = t["after"][i[b]]
                    assert (after >= 0).all()
                    offset = h[after, -10:, j[b], :3] - h[key[b], -1, j[b], :3][:, None]
                    crossed = np.linalg.norm(offset, axis=2) >= 100
                    assert crossed[:, -1].all()
                    lead = (1 + crossed.argmax(1)) / 2
                    low, high = bounds(y[a], d.series.to_numpy()[key[a]])
                    rows.append(
                        dict(
                            side=["T", "CT"][side],
                            model=model,
                            cut=cut,
                            pool=pool,
                            rounds=len(np.unique(group[m])),
                            calls=len(a),
                            hits=len(b),
                            misses=len(a) - len(b),
                            forecast=score[a].mean(),
                            observed=y[a].mean(),
                            low=low,
                            high=high,
                            site=t["aim"][i[a], j[a]].sum(),
                            drew=slot[a, 5].sum(),
                            lost=slot[a, 8:].any(1).sum(),
                            lead=np.median(lead),
                            by_half=(lead <= 0.5).sum(),
                            by_one=(lead <= 1).sum(),
                            absent=(t["after"][i[a]] < 0).sum(),
                        )
                    )
                if model != "items" or cut != 0.5:
                    continue
                for c in calls[np.argsort(-score[calls], kind="stable")]:
                    a, u = i[c], j[c]
                    z = d.iloc[key[c]]
                    end = t["after"][a]
                    name = ["T", "CT"][side] + str(u % 5 + 1)
                    where = (["upper", "lower"] if z["map"] == "nuke" else ["left", "right"])[t["site"][a]]
                    cases.append(
                        dict(
                            side=side,
                            match=" vs ".join(v.upper() for v in z.pair.split("|")),
                            arena=z["map"].title(),
                            rnd=int(z["round"]),
                            clock=int(sec[c]),
                            slot=name,
                            where=where,
                            forecast=float(p[c]),
                            baseline=float(q[c]),
                            site=float(p[c] * aim[c]),
                            distance=round(float(g["stride"][a, -2:, u].sum() * 125)),
                            drew=bool(slot[c, 5]),
                            lost=bool(slot[c, 8:].any()),
                            utility=bool(slot[c, 1]),
                        )
                    )
                    dist = []
                    if end >= 0:
                        path = h[end, -10:, u]
                        dist = [
                            round(float(v)) if hp > 0 else None
                            for v, hp in zip(
                                np.linalg.norm(path[:, :3] - h[key[c], -1, u, :3], axis=1), path[:, 5], strict=True
                            )
                        ]
                    answers.append(dict(hit=bool(y[c]), approach=bool(t["aim"][a, u]), won=bool(z.win), dist=dist))
    pd.DataFrame(rows).to_csv(OUT / "stagecall.csv", index=False)
    for side in (0, 1):
        for hit in (True, False):
            idx = next(k for k, c in enumerate(cases) if c["side"] == side and answers[k]["hit"] == hit)
            print(idx, cases[idx], answers[idx])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__START__") == 1
    contents = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "start.html").write_text(template.replace("__START__", contents))


if __name__ == "__main__":
    main()

"""First directional group call in a round, with a local spectator viewer.

Cards are selected using strict event, team and map predictions only.
Each card shows ten slots at the forecast clock. Outcome fields,
including five-second movement, remain separate until reveal.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitjoint16 import data, decode, labels
from history16 import OUT, development, load_forecasts
from leanwarn16 import first


def main():
    d, h, _, _ = development()
    g, t = data()
    n = len(load_forecasts()[0])
    r = t["r"]
    with np.load(OUT / "commitstrict-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        scores = {k: decode(z[k]) for k in ("full", "motion", "aim", "wrong")}
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    y = labels(t)
    truth = np.c_[y, y.all(1)]
    active = (g["step"][:, 0, -1] > 0.25) & g["live"]
    rows = []
    picks = {}
    for j, name in enumerate(("push", "reinforce", "both")):
        started = active[:, :5].sum(1) >= 2 if j == 0 else active[:, 5:].any(1)
        if j == 2:
            started &= active[:, :5].sum(1) >= 2
        for k, prob in scores.items():
            for cut in [0.15, 0.25, 0.35] if j == 2 else [0.5, 0.65, 0.75]:
                criteria = prob[:, j] >= cut
                for mode, eligible in (("all", r >= 0), ("early", ~started)):
                    calls = first(criteria & eligible, rd, sec)
                    if not len(calls):
                        continue
                    if mode == "all" and k == "full" and cut == 0.5:
                        picks[name] = calls
                    for pool, mask in (("both", r >= 0), ("core", r < n), ("extra", r >= n)):
                        ix = calls[mask[calls]]
                        if not len(ix):
                            continue
                        hits = truth[ix, j]
                        actual = hits.sum()
                        rows.append(
                            dict(
                                pool=pool,
                                task=name,
                                model=k,
                                scope=mode,
                                cut=cut,
                                n=len(ix),
                                hits=actual,
                                misses=len(ix) - actual,
                                mean=prob[ix, j].mean(),
                                observed=hits.mean(),
                                rounds=np.unique(rd[eligible & mask]).size,
                                started=started[ix].sum(),
                                endpoint_missing=(t["after"][ix] < 0).sum(),
                                t_win=d.win.to_numpy()[r[ix]].mean(),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitcall.csv", index=False)
    print(df.query("pool=='both' and model=='full' and cut==.5").round(4).to_string(index=False))
    cases = []
    answers = []
    for task, which in picks.items():
        j = int(task == "reinforce")
        for i in which[np.argsort(-scores["full"][which, j], kind="stable")]:
            f = d.iloc[r[i]]
            site = (["Upper", "Lower"] if f["map"] == "nuke" else ["Left", "Right"])[t["site"][i]]
            case = dict(
                task=j,
                match=" vs ".join(x.upper() for x in f.pair.split("|")),
                map=f["map"].title(),
                sec=int(sec[i]),
                rnd=int(f["round"]),
                site=site,
                near=g["route"][i, 0].round().astype(int).tolist(),
                live=g["live"][i].tolist(),
                face=np.where(g["norm"][i, 0] > 0, np.arccos(g["align"][i, 0, :, 0].clip(-1, 1)) * 180 / np.pi, -1)
                .round()
                .astype(int)
                .tolist(),
                steps=(250 * g["step"][i, 0, -1]).round().astype(int).tolist(),
                c4=np.flatnonzero(g["carrier"][i]).tolist(),
                p=scores["full"][i].tolist(),
                motion=scores["motion"][i].tolist(),
            )
            answer = dict(
                movers=np.flatnonzero(t["aim"][i]).tolist(),
                ok=bool(truth[i, j]),
                available=bool(t["after"][i] >= 0),
                won=bool(f.win),
            )
            cases.append(case)
            answers.append(answer)
    for j in [0, 1]:
        ids = [i for i, v in enumerate(cases) if v["task"] == j]
        for index in [ids[0], next(i for i in ids if not answers[i]["ok"])]:
            c = cases[index]
            print(
                j, index, c["match"], c["map"], c["site"], c["rnd"], c["sec"], c["p"][j], c["motion"][j], answers[index]
            )
    tpl = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(dict(cases=cases, answers=answers), allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    assert tpl.count("__GROUP_DATA__") == 1
    path = OUT / "dueldesk_local" / "approach.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(tpl.replace("__GROUP_DATA__", payload))


if __name__ == "__main__":
    main()

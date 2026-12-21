"""Preplant spectator thresholds at ordinary five-second pauses.

Calculate name risk from the independent-clock linked logits reweighted
to the all-cause count model. Marks highlight the highest individual
risks and have no bearing on the team call. All endings remain eligible.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugecall16 import slot
from strandgrid16 import targets
from strandmerge16 import calibrate, setup
from weavefit16 import distribution
from weavegrid16 import SETS


def main():
    d = development()[0]
    g, z, _, counts, guide, _ = setup()
    live = g["live"]
    pre = ~g["post"]
    lag = targets()
    true = (lag > 0).reshape(-1, 2, 5).sum(2)
    a, b = np.indices((6, 6)).reshape(2, -1)
    mean = counts @ (a + b)
    win = (counts * guide).sum(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    risk = np.zeros(live.shape)
    for start in range(0, len(d), 384):
        u = slice(start, start + 384)
        p = distribution(z["joint"][u], z["terms"][u], live[u])
        risk[u] = calibrate(p, counts[u]) @ SETS
    np.testing.assert_allclose(risk.sum(1), mean, atol=2e-6)
    swing = np.column_stack([counts @ (b > a), counts @ (a > b)])
    direction = swing.argmax(1)
    hit = np.where(direction == 0, true[:, 1] > true[:, 0], true[:, 0] > true[:, 1])
    eligible = pre & g["hidden"] & g["quiet"]
    rows = []
    cases = []
    answers = []
    for mode, (mask, prob, good, selected) in enumerate(
        [
            (pre, counts @ (a + b >= 3), true.sum(1) >= 3, 0.5),
            (pre, swing.max(1), hit, 0.7),
            (eligible, 1 - counts[:, 0], true.sum(1) > 0, 0.4),
        ]
    ):
        for cut in [0.25, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]:
            ix = first(mask & (prob >= cut), rd, sec)
            if len(ix) < 10:
                continue
            yes = ix[good[ix]]
            delay = np.where(lag[yes] > 0, lag[yes], 999)
            lead = delay.min(1) / 64
            top = risk[ix].argmax(1)
            lo, hi = bounds(good[ix], d.series.to_numpy()[ix])
            rows.append(
                dict(
                    mode=mode,
                    cut=cut,
                    eligible=np.unique(rd[mask]).size,
                    n=len(ix),
                    correct=len(yes),
                    miss=len(ix) - len(yes),
                    expected=prob[ix].mean(),
                    actual=good[ix].mean(),
                    lo=lo,
                    hi=hi,
                    median=np.median(lead) if len(lead) else None,
                    one=(lead >= 1).sum(),
                    two=(lead >= 2).sum(),
                    top_lost=(lag[ix, top] > 0).sum(),
                )
            )
            if cut != selected:
                continue
            for k in ix[np.argsort(-prob[ix], kind="stable")]:
                row = d.iloc[k]
                team = "T" if direction[k] == 0 else "CT"
                other = "CT" if team == "T" else "T"
                question = [
                    "Will at least three players fall in the next five seconds?",
                    f"Will {team} lose fewer players than {other} in five seconds?",
                    "Will anyone fall within five seconds despite no open line?",
                ][mode]
                named = [slot(j) for j in np.argsort(-risk[k])[: 3 if mode == 0 else 1] if live[k, j]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(s.upper() for s in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[k]),
                        t=int(live[k, :5].sum()),
                        ct=int(live[k, 5:].sum()),
                        named=named,
                        question=question,
                        prob=float(prob[k]),
                        win=float(win[k]),
                        mean=float(mean[k]),
                        risk=[float(v) if h else None for v, h in zip(risk[k], live[k], strict=True)],
                    )
                )
                answers.append(
                    dict(
                        ok=bool(good[k]),
                        won=bool(row.win),
                        lost=[[slot(j), float(lag[k, j]) / 64] for j in np.argsort(lag[k]) if lag[k, j] > 0],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "strandcall.csv", index=False)
    print(
        df.query("(mode==0 and cut==.5) or (mode==1 and cut==.7) or (mode==2 and cut==.4)")
        .round(5)
        .to_string(index=False)
    )
    for mode in range(3):
        for ok in [True, False]:
            k = next(k for k, c in enumerate(cases) if c["mode"] == mode and answers[k]["ok"] == ok)
            print(k, {h: v for h, v in cases[k].items() if h != "risk"}, answers[k])
    page = Path(__file__).with_suffix(".html").read_text()
    assert page.count("__DATA__") == 1
    data = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "strand.html").write_text(page.replace("__DATA__", data))


if __name__ == "__main__":
    main()

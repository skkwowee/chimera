"""Columbite. Compare five-second sets and trade consequences.

Development only. Common against Solo and Reply against Roles for
five-second loss set Brier. Rows in the joint forecast represent
first killer side and trade status or no unique first kill. Columns
are CT net gain, no gain and T net gain. A lead holds if the first
killer's team has net gain. Score all readings including no kill.
Series intervals at fixed fits.
"""

import numpy as np
import pandas as pd
from columbitebranch16 import DIFF, GAIN, GROUP, IDS, labels, match
from columbitebranch16 import FILE as BRANCH
from columbitecompare16 import FILE as RACE
from columbiteset16 import BITS, PRICE, L, R
from columbiteset16 import FILE as SET
from smithsonitescore16 import OUT, development, gather, sample, screen, subset
from tantaliteset16 import FILE as OLD
from tidetail16 import intervals


def loss(rows, z, frame, s, key, pred, main):
    keys = list(pred)
    cost = np.column_stack(list(pred.values()))
    for scope, ix in [("all", np.arange(len(frame))), ("first", np.unique(z["r"], return_index=True)[1])]:
        val = cost[ix]
        j = keys.index(main)
        r = intervals(frame.iloc[ix], np.ones(len(ix)), val - val[:, j : j + 1])
        for i, k in enumerate(keys):
            if j == i:
                continue
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task="all_" + key,
                    n=len(ix),
                    model=main,
                    ref=k,
                    score=val[:, j].mean(),
                    base=val[:, i].mean(),
                    gain=val[:, i].mean() - val[:, j].mean(),
                    **{h: v[i] for h, v in r.items()},
                )
            )


def outcomes(u):
    c = u.reshape(-1, 5, 3)
    return dict(
        hold=c[:, 0:2, 2].sum(1) + c[:, 2:4, 0].sum(1),
        flip=c[:, 0:2, 0].sum(1) + c[:, 2:4, 2].sum(1),
        still=c[:, 1, 2] + c[:, 3, 0],
        failed=c[:, 0, :2].sum(1) + c[:, 2, 1:].sum(1),
        draw=c[:, :4, 1].sum(1),
        traded=c[:, [1, 3]].sum((1, 2)),
    )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    idx, _ = labels(z)
    target = BITS[idx]
    change = np.eye(3)[np.sign(DIFF) + 1]
    group = GROUP[match(z)]
    sequence = np.eye(15)[group * 3 + GAIN[idx].argmax(1)]
    y = outcomes(sequence)
    hidden = screen(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        f = gather(SET, z, s)
        h = gather(BRANCH, z, s)
        c = gather(RACE, z, s)
        direct = c.pop("direct")
        full = {**f, **c, **{("b_" + k if k in f else k): v for k, v in h.items()}}
        count = {k: v[:, :36] for k, v in full.items()}
        person = {k: v[:, 36:46] for k, v in full.items()}
        ally = {k: v[:, 75:95] for k, v in full.items()}
        old = gather(OLD, z, s)["joint"]
        win = {k: v[:, 71] for k, v in full.items()}
        win.update(current=gather(PRICE, z, s)["base"], old=old[:, 71])
        gain = {k: v @ change for k, v in count.items()}
        gain.update(old=old[:, :36] @ change, direct=direct[:, 15:], race=direct[:, :15].reshape(-1, 5, 3).sum(1))
        seq = {k: v[:, 95:] for k, v in h.items()}
        seq["race"] = direct[:, :15]
        # Give the direct conditional head Reply's first-event margin.
        q = seq["race"].reshape(-1, 5, 3)
        cond = q / q.sum(2, keepdims=True).clip(1.0e-20)
        seq["matched"] = (cond * seq["reply"].reshape(-1, 5, 3).sum(2, keepdims=True)).reshape(-1, 15)
        np.testing.assert_allclose(seq["matched"].sum(1), 1, atol=2.0e-6)
        gain["matched"] = seq["matched"].reshape(-1, 5, 3).sum(1)
        results = {k: outcomes(v) for k, v in seq.items()}
        for main in ("common", "reply", "deep"):
            loss(rows, z, frame, s, "set", {k: v[:, 73] for k, v in {**full, "old": old}.items()}, main)
        for tag, mask in [("all", hidden | ~hidden), ("blocked", hidden), ("active", ~hidden)]:

            def score(task, truth, pred, models, tag=tag, mask=mask, s=s):
                subset(rows, z, frame, s, mask, tag, task, truth, pred, models)

            score("win", z["win"], win, ["common", "reply", "deep"] if tag == "all" else ["deep"])
            score("gain", GAIN[idx], gain, ["reply", "deep"])
            score("sequence", sequence, seq, ["reply"])
            if tag != "all":
                continue
            score("ally", target[:, L] * target[:, R], ally, ["common", "reply"])
            score("person", target, person, ["common", "reply"])
            score("count", np.eye(36)[IDS[idx]], count, ["common", "reply"])
            for task, truth in y.items():
                score(task, truth, {k: v[task] for k, v in results.items()}, ["reply"])
        print(s, {k: round(((v - GAIN[idx]) ** 2).sum(1).mean(), 7) for k, v in gain.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "columbitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()

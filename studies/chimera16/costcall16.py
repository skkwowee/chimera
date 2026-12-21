"""Compare the predicted first target with the predicted sole casualty.

Select the first preplant clock in each round where one player reaches
20 percent, with a second deck restricted to conflicting picks. Credit
all correct calls in a first-tick tie for this replay drill. Report
fractional tie mass too. No after-cutoff value ranks a call.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from costgrid16 import read
from costjoint16 import targets
from costnamed16 import bank, player
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first


def main():
    d, h, _, _ = development()
    t = read()
    r = t["r"]
    pred, hit = bank(t)
    y = player(targets(t))
    p = pred["full"][:, :10]
    harm = hit @ np.eye(10)[J]
    a = harm.argmax(1)
    b = p.argmax(1)
    score = p.max(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    with np.load(OUT / "costvalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        win = f["full"]
    with np.load(OUT / "costfate-local.npz") as f:
        term = f["full"] * hit[:, :, None]
    by_recipient = term[:, :, 1] @ np.eye(10)[J]
    by_shooter = term[:, :, 2] @ np.eye(10)[I]
    np.testing.assert_allclose(by_recipient + by_shooter, p)
    hp = h[r, -1, :, 5]
    cases = []
    answers = []
    rows = []
    for mode, mask in enumerate([r >= 0, a != b]):
        for cut in [0.15, 0.2, 0.3]:
            ids = first((score >= cut) & mask, rd, sec)
            good = y[ids, b[ids]] > 0
            other = y[ids, a[ids]] > 0
            at = t["time"][ids]
            low, high = bounds(good, d.series.to_numpy()[r[ids]])
            rows.append(
                dict(
                    scope=["all", "conflict"][mode],
                    cut=cut,
                    rounds=np.unique(rd[mask]).size,
                    n=len(ids),
                    hits=good.sum(),
                    misses=(~good).sum(),
                    fractional=y[ids, b[ids]].sum(),
                    ref_hits=other.sum(),
                    forecast=score[ids].mean(),
                    rate=good.mean(),
                    low=low,
                    high=high,
                    tied=((t["mass"][ids] > 0).sum(1) > 1).sum(),
                    no_contact=(at > 192).sum(),
                    lead1=(good & (at >= 64)).sum(),
                    lead_median=np.median(at[good]) / 64,
                )
            )
            if cut != 0.2:
                continue
            for i in ids[np.argsort(-score[ids], kind="stable")]:
                row = d.iloc[r[i]]
                cases.append(
                    dict(
                        mode=mode,
                        match=" vs ".join(v.upper() for v in row.pair.split("|")),
                        map=row["map"].title(),
                        rnd=int(row["round"]),
                        sec=int(sec[i]),
                        a=int(a[i]),
                        b=int(b[i]),
                        win=float(win[i]),
                        hp=hp[i].astype(int).tolist(),
                        target=harm[i].tolist(),
                        risk=p[i].tolist(),
                        recipient=by_recipient[i].tolist(),
                        shooter=by_shooter[i].tolist(),
                    )
                )
                links = np.flatnonzero(t["mass"][i] > 0)
                answers.append(
                    dict(
                        ok=bool(y[i, b[i]] > 0),
                        won=bool(row.win),
                        tick=int(t["time"][i]),
                        pairs=[[int(I[k]), int(J[k]), int(t["code"][i, k])] for k in links],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "costcall.csv", index=False)
    print(df.query("cut==.2").round(5).to_string(index=False))
    for mode in (0, 1):
        for ok in (True, False):
            j = next(i for i, v in enumerate(cases) if v["mode"] == mode and answers[i]["ok"] == ok)
            c = cases[j]
            print(
                j,
                {k: v for k, v in c.items() if not isinstance(v, list)},
                c["target"][c["a"]],
                c["risk"][c["b"]],
                answers[j],
            )
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__COST__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "exchange.html").write_text(template.replace("__COST__", payload))


if __name__ == "__main__":
    main()

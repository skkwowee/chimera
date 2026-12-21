"""Iroko. Development Brier comparisons on all regular preplant clocks.

Primary is Sequence vs Parallel on trade, strict, all. Positive gains
favor Sequence. NLL and ECE (ten fixed bins) for binary events. Summed
Brier for first death (21), its directed killer pair (52 including
no death and unknown), and seven endings. Models assume a living
opposing killer for every death. Credit is Brier summed across all
ten possible traders plus no trade. Compare against the independent
auxiliary trade head separately via slot averages over living players.
Quiet requires no current estimated open opposing sight, no living
player's recent shots or any recorded recent gun damage in last second.
First is earliest per round. Intervals resample whole series with held
predictions fixed. Maps can share series. Sumac is a selected reference.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK, TASK
from irokonet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def expand(win, onset, end, actor, pair, credit=None):
    p = dict(
        win=win,
        start=onset,
        end=end,
        pair=pair,
        early=onset[:, :20:2].sum(1),
        late=onset[:, 1:20:2].sum(1),
        death=onset[:, :20].sum(1),
        trade=end[:, [2, 3, 5, 6]].sum(1),
        safe=end[:, 2] + end[:, 5],
        lost=end[:, 3] + end[:, 6],
    )
    if credit is not None:
        p["credit"] = np.c_[credit, 1 - p["trade"]]
    for j, name in enumerate(TASK):
        p["slot_" + name] = actor[:, :, j]
    for k in ("start", "end", "pair", "credit"):
        if k in p:
            np.testing.assert_allclose(p[k].sum(1), 1, atol=2e-6)
    return p


def actual(t):
    v = t["start"] // 2
    k = t["author"]
    pairs = np.where(v == 10, 50, np.where(k < 0, 51, v * 5 + k))
    return expand(
        t["won"], np.eye(21)[t["start"]], np.eye(7)[t["end"]], t["targets"], np.eye(52)[pairs], t["targets"][:, :, -1]
    )


def read(t, s, key):
    with np.load(path(s, key)) as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        z = f["pred"].astype(float)
    if z.shape[1] == 1:
        return dict(win=z[:, 0])
    joint = z[:, 109:209].reshape(-1, 10, 2, 5).sum(2)
    pair = np.c_[joint.reshape(len(z), 50), z[:, 21], np.zeros(len(z))]
    return expand(
        z[:, 0],
        z[:, 1:22],
        z[:, 22:29],
        z[:, 29:109].reshape(-1, 10, 8),
        pair,
        None if key == "parallel" else z[:, 209:],
    )


def refs(t, y, s):
    with np.load(OUT / f"irokostock-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        for goal, tag in zip(("early", "death", "trade"), ("y64", "y192", "trade"), strict=True):
            np.testing.assert_array_equal(f[tag], y[goal])
        for k in ("stock", "optical"):
            yield k, dict(win=f[k], early=f[k + "64"], death=f[k + "192"], trade=f[k + "_trade"])
    if s == "strict":
        with np.load(OUT / "sumacblend-strict-clock-local.npz") as f:
            np.testing.assert_array_equal(f["r"], t["r"])
            yield "sumac", dict(win=f["average"])


def cost(t, k, y, p):
    err = (y - p) ** 2
    if k.startswith("slot_"):
        return (err * t["live"]).sum(1) / t["live"].sum(1)
    return err.sum(1) if err.ndim > 1 else err


def score(t, d, rows, s):
    r = t["r"]
    x = np.arange(len(r))
    shot = (t["action"][..., [0, 4]].sum(2) * t["live"]).sum(1)
    quiet = ~t["state"][..., 9].any((1, 2)) & (shot == 0) & (t["action"][..., [2, 3, 6, 7]].sum((1, 2)) == 0)
    scopes = dict(all=x, first=first(t["g"], t["clock"], -x), quiet=x[quiet], five=x[t["live"].all(1)])
    y = actual(t)
    loss = {}

    def measure(key, p):
        loss[key] = {k: cost(t, k, y[k], v) for k, v in p.items()}
        for k in ("win", "early", "death", "trade", "safe", "lost", "late"):
            if k not in p:
                continue
            u = p[k]
            a = y[k]
            err = np.bincount((10 * u).astype(int).clip(0, 9), u - a)
            nll = -np.log(np.where(a > 0, u, 1 - u).clip(1e-7, 1))
            rows.append(
                dict(
                    split=s,
                    scope="cal",
                    task=k,
                    model=key,
                    n=len(u),
                    base=a.mean(),
                    score=u.mean(),
                    ece=abs(err).sum() / len(u),
                    nll=nll.mean(),
                )
            )

    for key in MAIN + (TEST if s == "strict" else ()):
        p = read(t, s, key)
        if key == "sequence":
            base = p
        measure(key, p)
    for key, p in refs(t, y, s):
        measure(key, p)
    for name, ix in scopes.items():
        boot = bootstrap(d, r[ix])
        for ref, goals in loss.items():
            if ref == "sequence":
                continue
            for k, v in goals.items():
                if name != "all" and (
                    ref in TEST or k not in ("win", "early", "death", "trade", "safe", "pair", "end")
                ):
                    continue
                a, b = v[ix], loss["sequence"][k][ix]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=k,
                        model="sequence",
                        ref=ref,
                        n=len(ix),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )
        for j in range(7):
            i = ix[t["end"][ix] == j]
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="branch",
                    model=str(j),
                    n=len(i),
                    base=len(i) / len(ix),
                    score=base["end"][ix, j].mean(),
                    observed=t["won"][i].mean() if len(i) else None,
                )
            )
        for k, width in (("pair", 50), ("credit", 10)):
            pred = base[k][ix, :width]
            slot = pred.argmax(1)
            actuals = y[k][ix]
            good = actuals[np.arange(len(ix)), slot]
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="top_" + k,
                    model="sequence",
                    n=len(ix),
                    hits=good.sum(),
                    events=(1 - actuals[:, width]).sum(),
                    score=pred.max(1).mean(),
                    observed=good.mean(),
                )
            )
    if s == "strict":
        np.savez(OUT / "irokoscore-local.npz", r=r, **base)


def main():
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    rows = []
    for s in SPLITS:
        score(t, d, rows, s)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "irokoscore.csv", index=False, float_format="%.9f")
    print(df.query("scope=='all' and task=='trade' and ref=='parallel'").to_string(index=False))


if __name__ == "__main__":
    main()

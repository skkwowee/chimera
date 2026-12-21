"""What does modeling the second pair add to the same first-kill forecast?

Keep Keel's first-kill time and directed probabilities fixed. Marginalize
over all openers and both times. 'cpu' divides the older replymix two-kill
mass by its own first-pair mass and uses the new first-pair prior. It
targets a second opposing firearm kill without the two-second trade
definition. Compare only shared labels. 'given' diagnostics reveal the
first pair and time bin for every method for which time is available.
Prospective scores never use those observations. Ambiguous kills match
the unique-event policy of islegrid. The other grid treated ties separately.

Winner tests use Keel's 29 branch values. 'transfer' adds the change in
their log odds to the 15-second forecast. 'half' scales this change by
one half. Comparisons are exploratory with fixed-prediction series
intervals. Only development series are included.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from keelnet16 import DEATH
from keelnet16 import path as first
from keelpay16 import path as values
from keelpay16 import sample
from keelvalue16 import full, join, metrics, odds
from larchnet16 import MAIN, SPLITS, TEST, I, J, path
from order16 import weights
from scipy.special import expit
from tidetail16 import intervals
from volleygrid16 import SECOND


def local(split):
    return OUT / f"larchscore-{split}-local.npz"


def old_law(split, r, p, a):
    with np.load(OUT / f"replymix-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        single = f["single"]
        two = f["two"]
    marginal = np.zeros((len(p), 50))
    given = np.zeros_like(marginal)
    count = np.arange(len(p))
    slot = np.eye(50)[SECOND].reshape(2000, 50)
    for u in range(0, len(p), 512):
        k = count[u : u + 512]
        den = single[k] + two[k].sum(2)
        assert not ((den == 0) & (p[k] > 0)).any()
        prob = two[k] / den.clip(min=1.0e-30)[..., None]
        marginal[k] = (p[k, :, None] * prob).reshape(len(k), 2000) @ slot
        b = a[k].clip(max=49)
        given[k[:, None], SECOND[b]] = prob[np.arange(len(k)), b]
    return marginal, given


def build(split):
    d = development()[0]
    z, code, _ = sample(d)
    with np.load(first(split, "round")) as f:
        r = f["r"]
        p = f["q240"][:, 0].astype(float)
        old = f["detail"].astype(float)
    with np.load(values(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        pay = f["full"]
    with np.load(OUT / f"keelearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prior = f["close_graft"]
        direct = f["weighted_state"]
    loc = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][loc], r)
    a, _, b = z["pos"][loc].T
    firstlag, _, nextlag = z["delay"][loc].T
    known = a < 50
    u = np.flatnonzero(known)
    bins = (firstlag[u] >= 64).astype(int)
    e = np.eye(29)[code[loc], 1:].reshape(len(r), 4, 7)
    y2 = np.eye(51)[b, :50]
    timed = np.eye(101)[np.where(b == 50, 100, 2 * b + (nextlag - firstlag > 128)), :100]
    fast = z["reply"][loc] == 2
    yret = y2 * fast[:, None]
    target = metrics(p, e)
    label = DEATH[(code[loc][u] - 1) % 7]
    loss = {}
    pred = {"prior": prior, "direct": direct}
    bank = {}

    def compare(task, key, y, q):
        assert np.isfinite(q).all() and y.shape == q.shape and q.min() > -1.0e-5 and q.max() < 1.00001
        loss[task + "_" + key] = np.square(y - q).reshape(len(y), -1).sum(1)

    def second(key, edge, given):
        compare("second", key, full(y2), full(edge))
        compare("givenpair", key, full(y2[u]), full(given[u]))
        for name, ix in [("killer", I), ("victim", J), ("team", I // 5)]:
            m = np.eye(ix.max() + 1)[ix]
            compare(name, key, full(y2 @ m), full(edge @ m))
            compare("given" + name, key, full(y2[u] @ m), full(given[u] @ m))
        compare("more", key, y2.sum(1), edge.sum(1))

    def branch(key, detail):
        j = join(detail)
        np.testing.assert_allclose(detail.sum(3), p, atol=1.0e-6)
        value = metrics(p, j)
        for task in ["sequence", "trade", "survive", "fall", "repeat", "returnkill"]:
            compare(task, key, target[task], value[task])
        cond = detail[u, bins, a[u]] / p[u, bins, a[u], None].clip(min=1.0e-30)
        compare("givenfall", key, label, cond[:, DEATH].sum(1))
        compare("giventrade", key, fast[u], cond[:, 4])
        compare("givenreply", key, e[u].sum(1), cond)
        pred[key] = (full(j) * pay).sum(1)
        if key in ["linked", "keel", "plain"]:
            bank["joint_" + key] = j
            bank["trade_" + key] = value["trade"][:, 0]

    branch("keel", old)
    second("cpu", *old_law(split, r, p.sum(1), a))
    for key in MAIN + (TEST if split == "strict" else ()):
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            prob = f["timed"][:, :100].astype(float)
            given = f["given"][:, :100].astype(float)
            ret = f["returns"].astype(float)
            detail = p[..., None] * f["cond"]
        pair = prob.reshape(-1, 50, 2).sum(2)
        cond = given.reshape(-1, 50, 2).sum(2)
        second(key, pair, cond)
        branch(key, detail)
        compare("timed", key, full(timed), full(prob))
        compare("giventimed", key, full(timed[u]), full(given[u]))
        compare("tradeactor", key, full(yret @ np.eye(10)[I]), full(ret @ np.eye(10)[I]))
        compare("tradepair", key, full(yret), full(ret))
        if key == "linked":
            bank.update(second=pair, respond=ret)
    for key in ["linked", "plain", "clock"]:
        delta = odds(pred[key]) - odds(pred["keel"])
        pred["transfer" + key] = expit(odds(prior) + delta)
        pred["half" + key] = expit(odds(prior) + 0.5 * delta)
    with np.load(OUT / f"keelvalue-{split}-local.npz") as f:
        np.testing.assert_allclose(f["win_round"], pred["keel"], atol=1e-6)
        pred["opening"] = f["win_round_first"]
    y = d.win.to_numpy()[r]
    for key, q in pred.items():
        compare("win", key, y, q)
    np.savez(
        local(split),
        r=r,
        known=known,
        **loss,
        **{"pred_" + k: v for k, v in pred.items()},
        **{"raw_" + k: v for k, v in bank.items()},
    )


def score():
    rows = []
    d = development()[0]
    for split in SPLITS:
        with np.load(local(split)) as f:
            frame = d.iloc[f["r"]]
            known = f["known"]
            loss = {k: f[k] for k in f if "_" in k and not k.startswith(("raw_", "pred_"))}
        for task in sorted({k.split("_")[0] for k in loss}):
            series = {k.split("_")[1]: v for k, v in loss.items() if k.startswith(task + "_")}
            subset = frame.iloc[known] if task.startswith("given") else frame
            pairs = [(k, "linked") for k in series if k != "linked" and not k.startswith(("transfer", "half"))]
            if task == "win":
                pairs += [("prior", k) for k in series if k.startswith(("transfer", "half"))]
            firsts = ~subset.duplicated(["series", "demo", "round"]).to_numpy()
            scopes = dict(round=np.ones(len(subset), bool), clock=np.ones(len(subset), bool))
            if task in ["win", "second", "trade", "sequence"]:
                scopes.update(
                    first=firsts, opening=subset.seconds.to_numpy() <= 30, late=subset.seconds.to_numpy() >= 80
                )
            for scope, mask in scopes.items():
                fr = subset.iloc[mask]
                w = weights(fr) if scope != "clock" else np.full(len(fr), 1 / len(fr))
                cases = (
                    pairs
                    if scope == "round"
                    else [
                        (a, b)
                        for a, b in pairs
                        if a in ("cpu", "plain", "keel", "prior", "opening", "clock", "direct")
                        and b in ("linked", "transferlinked")
                    ]
                )
                diff = np.stack([(series[a] - series[b])[mask] for a, b in cases], 1)
                ci = intervals(fr, w, diff)
                for j, (a, b) in enumerate(cases):
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(fr),
                            base=w @ series[a][mask],
                            score=w @ series[b][mask],
                            gain=w @ diff[:, j],
                            **{k: v[j] for k, v in ci.items()},
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "larchscore.csv", index=False, float_format="%.10f")
    print(
        frame.query("split=='strict' and scope=='round' and ref in ('keel','cpu','plain','prior')")
        .iloc[:, :13]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        for split in [args.split] if args.split else SPLITS:
            build(split)
    if not args.split:
        score()

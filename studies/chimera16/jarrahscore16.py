"""Paired development comparisons with Iroko's first kill law fixed.

One vote per preplant pause. Seven classes, trader and first-contact
partner (with direction) use summed multiclass Brier including the
null. Follow-up head scores are sums of separate binary losses over
all ten player slots. Each event requires an initial valid kill and
the slot belonging to a different living teammate of the victim.
Conditional rows diagnose outcomes given the realized opening link
and time bin among known opposing killers. They are never forecasts
available at the pause. ECE uses ten bins. Series intervals condition
on fitted predictions. Positive gain favors Role or Chain.
"""

import jarrahrace16 as race
import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from irokonet16 import path as prior
from jarrahbank16 import AUX, labels
from jarrahnet16 import CONTROL, MAIN, path
from jarrahvalue16 import design, logistic
from rotateroute16 import bootstrap
from scipy.special import expit


def price(d, t, s, target):
    # Same roster regression and penalties as Jarrah Value Simple.
    # Replace the minimum casualty counts with those for a repeat kill.
    count = t["live"].reshape(-1, 2, 5).sum(2)
    losses = np.array([[0, 0], [1, 0], [1, 1], [2, 0], [0, 1], [1, 1], [0, 2]])
    size = count[:, None, :]
    fraction = np.minimum(losses / size, 1.0)
    danger = (size < size[:, :, ::-1]) * fraction
    codes = np.broadcast_to(np.eye(7)[None, :, 1:], (len(count), 7, 6))
    branch = np.concatenate([codes, fraction, danger, losses >= size], axis=2)
    x = t["roster"].astype(float)
    out = np.full((len(x), 7), np.nan)
    for train, test in zip(*folds(d, t["r"], s), strict=True):
        z = design(x, train)
        coef = logistic(z[train], branch[train, target[train]], t["won"][train])
        m = z.shape[1] + 1
        out[test] = expit((coef[0] + z[test] @ coef[1:m])[:, None] + branch[test] @ coef[m:])
    assert np.isfinite(out).all()
    return out


def credit(x):
    return np.c_[x, 1 - x.sum(1)]


def truth(t, f):
    n = len(f)
    ix = np.flatnonzero(t["author"] >= 0)
    v = t["start"][ix] // 2
    k = 5 * (1 - v // 5) + t["author"][ix]
    members = 5 * (v[:, None] // 5) + np.arange(5)
    aux = np.zeros((n, 10, 4))
    legal = (members != v[:, None]) & t["live"][ix[:, None], members]
    aux[ix[:, None], members] = labels(t, ix, v, k) * legal[:, :, None]
    trade = t["targets"][:, :, -1]
    yes = trade.sum(1)
    safe = np.isin(t["end"], [2, 5]).astype(float)
    core = dict(
        win=t["won"],
        end=np.eye(7)[t["end"]],
        trade=yes,
        safe=safe,
        credit=credit(trade),
        cond_trade=yes[ix],
        cond_safe=safe[ix],
        cond_credit=credit(trade[ix[:, None], members]),
    )
    for j, key in enumerate(AUX):
        core[key] = aux[:, :, j]
    terminal = np.where(t["start"] == 20, 0, 1 + 3 * (t["start"] // 10) + f[:, 1])
    first = np.where(f[:, 0] == 10, 20, (t["start"] // 10) * 10 + f[:, 0])
    race_y = dict(
        win=t["won"],
        end=np.eye(7)[terminal],
        stop=(f[:, 1] == 1).astype(float),
        repeat=(f[:, 1] == 2).astype(float),
        partner=np.eye(21)[first],
        cond_end=np.eye(3)[f[ix, 1]],
    )
    return core, race_y, terminal, ix


def end(onset, a, b):
    group = onset[:, :20].reshape(-1, 2, 10).sum(2)
    law = np.c_[onset[:, 20], np.stack([group - a - b, a, b], 2).reshape(-1, 6)]
    assert law.min() >= -2.0e-6
    np.testing.assert_allclose(law.sum(1), 1, atol=2.0e-6)
    return law


def measure(rows, d, t, s, keys, stage, table, target):
    main = keys[0]
    r = t["r"]
    shot = (t["action"][..., [0, 4]].sum(2) * t["live"]).sum(1)
    quiet = ~t["state"][..., 9].any((1, 2)) & (shot == 0) & (t["action"][..., [2, 3, 6, 7]].sum((1, 2)) == 0)
    regions = dict(
        all=np.arange(len(r)),
        quiet=np.flatnonzero(quiet),
        first=first(t["g"], t["clock"], -np.arange(len(r))),
        five=np.flatnonzero(t["live"].all(1)),
    )
    hold = np.flatnonzero(t["author"] >= 0)

    def cost(p, k):
        diff = (p - target[k]) ** 2
        return diff.sum(1) if diff.ndim == 2 else diff

    err = {m: {k: cost(v, k) for k, v in table[m].items()} for m in keys}
    for name, ids in regions.items():
        boot = bootstrap(d, r[ids])
        if name == "all":
            observed = bootstrap(d, r[hold])
        for m in keys:
            for k, v in err[m].items():
                if name != "all" and (
                    k not in ("win", "trade", "end", "stop", "repeat", "credit")
                    or m not in ("pool", "single", "iroko", "direct", "coarse", "three", "roster")
                ):
                    continue
                if m == main:
                    continue
                diag = k.startswith("cond_")
                index = slice(None) if diag else ids
                a = v[index]
                b = err[main][k][index]
                rows.append(
                    dict(
                        stage=stage,
                        split=s,
                        scope=name,
                        task=k,
                        model=main,
                        ref=m,
                        n=len(a),
                        base=a.mean(),
                        score=b.mean(),
                        **(observed if diag else boot)(a - b),
                    )
                )
    for m in keys:
        for k, p in table[m].items():
            y = target[k]
            if k in ("credit", "partner"):
                pred = p[:, :-1]
                pick = pred.argmax(1)
                correct = y[np.arange(len(p)), pick]
                rows.append(
                    dict(
                        stage=stage,
                        split=s,
                        scope="pick",
                        task=k,
                        model=m,
                        n=int((1 - y[:, -1]).sum()),
                        hits=int(correct.sum()),
                        score=pred.max(1).mean(),
                        base=correct.mean(),
                    )
                )
            if p.ndim != 1:
                continue
            diff = np.bincount((p * 10).astype(int).clip(0, 9), p - y)
            rows.append(
                dict(
                    stage=stage,
                    split=s,
                    scope="cal",
                    task=k,
                    model=m,
                    n=len(y),
                    base=y.mean(),
                    score=p.mean(),
                    nll=-np.log(np.where(y, p, 1 - p).clip(1e-7, 1)).mean(),
                    ece=abs(diff).sum() / len(y),
                )
            )
    if s == "strict":
        for i in range(7):
            active = target["end"][:, i] > 0
            rows.append(
                dict(
                    stage=stage,
                    split=s,
                    scope="class",
                    task=str(i),
                    model=main,
                    n=active.sum(),
                    base=active.mean(),
                    score=table[main]["end"][:, i].mean(),
                    rate=t["won"][active].mean(),
                )
            )


def score(d, t, s, y, z, target, ix, rows):
    r = t["r"]
    with np.load(prior(s, "sequence")) as f:
        np.testing.assert_array_equal(f["r"], r)
        net = f["pred"].astype(float)
    with np.load(OUT / f"jarrahvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        val = dict(f)
    q = net[:, 22:29]
    table = dict(
        iroko=dict(
            win=val["simple_conditional"],
            end=q,
            trade=q[:, [2, 3, 5, 6]].sum(1),
            safe=q[:, [2, 5]].sum(1),
            credit=credit(net[:, 209:]),
        )
    )
    keys = MAIN + (CONTROL if s == "strict" else ())
    for key in keys:
        with np.load(path(s, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["ix"], ix)
            h = f["pred"].astype(float)
            c = f["cond"].astype(float)
        a, b = h[:, :, :2].reshape(-1, 2, 5, 2).sum(2).transpose(2, 0, 1)
        law = end(net[:, 1:22], b, a - b)
        win = (law * val["simple_price"]).sum(1)
        p = dict(
            win=win,
            end=law,
            trade=a.sum(1),
            safe=b.sum(1),
            credit=credit(h[:, :, 0]),
            cond_trade=c[:, :, 0].sum(1),
            cond_safe=c[:, :, 1].sum(1),
            cond_credit=credit(c[:, :, 0]),
        )
        if key != "single":
            for j, k in enumerate(AUX):
                p[k] = h[:, :, 2 + j]
        table[key] = p
    measure(rows, d, t, s, keys + ("iroko",), "trade", table, y)
    extended = price(d, t, s, target)
    race_table = dict(
        three=dict(win=val["simple_conditional"]),
        roster=dict(win=val["simple_direct"]),
        coarse=dict(win=val["simple_coarse"]),
    )
    keys = race.MAIN + (race.CONTROL if s == "strict" else ())
    for key in keys:
        with np.load(race.path(s, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["ix"], ix)
            first = f["contact"].astype(float).reshape(-1, 20)
            c = f["cond"].astype(float)
            a, b = f["mass"].astype(float).transpose(2, 0, 1)
        law = end(net[:, 1:22], a, b)
        win = (law * extended).sum(1)
        race_table[key] = dict(
            win=win, end=law, stop=a.sum(1), repeat=b.sum(1), partner=credit(first), cond_end=np.c_[1 - c.sum(1), c]
        )
    measure(rows, d, t, s, keys + ("three", "coarse", "roster"), "race", race_table, z)
    if s == "strict":
        np.savez(
            OUT / "jarrahscore-local.npz",
            r=r,
            **race_table["chain"],
            role=table["role"]["credit"],
            trade=table["role"]["trade"],
            safe=table["role"]["safe"],
            deal=table["role"]["deal"],
            direct=race_table["direct"]["win"],
            roster=val["simple_direct"],
        )


def main():
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    y, z, target, ix = truth(t, race.race(t))
    rows = []
    for s in SPLITS:
        score(d, t, s, y, z, target, ix, rows)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "jarrahscore.csv", index=False, float_format="%.9f")
    primary = "scope=='all' and ((task=='trade' and ref=='pool') or (task=='end' and ref=='direct'))"
    print(df.query(primary).to_string(index=False))


if __name__ == "__main__":
    main()

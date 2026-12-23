"""Unconditional first two outcomes and conditional second diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclasefeldspargraph16 import FILE as COVER
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaselapisisolate16 import m, terms
from crocoiteeuclaseopalscore16 import labels, load, losses, score
from crocoiteeuclasesphenelaw16 import FILE, MODES, OUT, SPLITS, graph

GRID = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])


def counts(x):
    t, c = x[:, :25].sum(1), x[:, 25:].sum(1)
    v = np.c_[
        1 - t[:, 0] - c[:, 0],
        t[:, 0] - t[:, 3] - t[:, 4],
        c[:, 0] - c[:, 3] - c[:, 4],
        t[:, 3],
        t[:, 4] + c[:, 3],
        c[:, 4],
    ]
    np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
    assert v.min() > -1e-6
    return v


def law(b, seq):
    _, _, _, _, normal, reply, again = graph(b)
    allowed = normal | reply | again
    v = seq.astype(float)
    p = v / (1 + v.sum(1, keepdims=True))
    w = p / (1 + v @ allowed.T)
    o = np.arange(50) < 25
    return np.stack([p, *[w * (v @ k.T) for k in (reply, again, allowed & o, allowed & ~o)]], 2)


def price(b, lost, tie, split):
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    t = b["state"][:, 0]
    label = terms(size, lost, t, "count")
    query = terms(size[:, None], np.minimum(GRID[None], size[:, None]), t[:, None], "count")
    table = np.zeros((len(lost), 6))
    state = np.zeros(len(lost))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        ok = tr & ~tie
        xx, st = m.transform(b["state"], ok)
        xt = st(b["state"][te])
        coef = m.logistic(np.c_[xx, 4 * label[ok]], b["win"][ok], penalty=120)
        table[te] = m.expit((xt @ coef[: xx.shape[1]])[:, None] + query[te] @ (4 * coef[xx.shape[1] :]))
        state[te] = m.expit(xt @ m.logistic(xx, b["win"][ok], penalty=120))
    return table, state


def evaluate(file, modes, refs, suffix, prefix="crocoiteeuclasesphene"):
    b, z, d, _ = load()
    trade, repeat, times, groups, tie = labels(b, z)
    f, g, *_ = graph(b)
    first = f.argmax(1)
    n = np.arange(len(first))
    has = times[:, 0] <= 128
    second = times[:, 1] <= 128
    lost = (f.astype(int) + g).reshape(len(f), 2, 25).sum(2)
    margin = lost[:, 1] - lost[:, 0]
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    cuts = units(dict(r=ids), r, dict(all=~tie, first=has & ~tie))
    rows = []
    with np.load(file) as a, np.load(COVER) as c:
        for split in SPLITS:
            table, state = price(b, lost, tie, split)
            win = {"state": losses(b["win"], state)}
            val = {}
            cond = {}
            early = {}
            for mode in ["sequence", *modes]:
                key = split + "_" + mode
                x = law(b, c[split + "_cover_seq"]) if mode == "sequence" else a[key].astype(float)
                q = x.sum(1)
                pm = counts(x)
                pred = (table * pm).sum(1)
                win[mode] = losses(b["win"], pred)
                val[mode] = np.c_[
                    (q[:, 0] - has) ** 2,
                    (q[:, 1] - trade) ** 2,
                    (q[:, 2] - repeat) ** 2,
                    (q[:, 3] + q[:, 4] - second) ** 2,
                    (pm @ (GRID[:, 1] - GRID[:, 0]) - margin) ** 2,
                    ((x[:, :, 0] - f) ** 2).sum(1),
                ]
                y = x[n, first, 1:] / x[n, first, :1].clip(1e-40)
                cond[mode] = np.c_[(y[:, 0] - trade) ** 2, (y[:, 1] - repeat) ** 2, (y[:, 2] + y[:, 3] - second) ** 2]
                if mode != "sequence":
                    early[mode] = np.c_[
                        (q[:, 5] - trade * (times[:, 1] <= 64)) ** 2, (q[:, 6] - repeat * (times[:, 1] <= 64)) ** 2
                    ]
            for ref in refs:
                score(
                    rows,
                    d,
                    {"all": cuts["all"]},
                    split,
                    "next",
                    val,
                    ["first", "trade", "repeat", "second", "margin", "link"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"first": cuts["first"]},
                    split,
                    "given",
                    cond,
                    ["given_trade", "given_repeat", "given_second"],
                    ref,
                )
                score(rows, d, {"all": cuts["all"]}, split, "price", win, ["win", "log"], ref)
                if ref != "sequence":
                    score(rows, d, {"all": cuts["all"]}, split, "short", early, ["trade64", "repeat64"], ref)
    pd.DataFrame(rows).to_csv(OUT / (prefix + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, ("frozen", "angle", "sequence"), "score")

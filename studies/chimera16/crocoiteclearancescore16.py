"""Matched tests of replacing and supplementing point displacements.
Use joint negative log probability, decisions and first alerts."""

import numpy as np
import pandas as pd
from crocoiteclearancenet16 import FILE, OPEN, RESPONSE, development, g, read, sample
from crocoitecontestscore16 import first
from crocoitecontestvalue16 import context, integrate
from crocoitetriobase16 import R
from crocoitetrioscore16 import EDGE, OUT, metrics, score, units


def models(f, old, start, split, s):
    r, j = f["r"], f["j"]

    def edges(mode):
        return start[split + "_peek"] if mode == "eye" else f[split + "_" + mode + "0"]

    def responses(mode):
        return old[split + "_peek"] if mode == "eye" else f[split + "_" + mode + "1"]

    for name, left, right in (
        ("eye", "eye", "eye"),
        ("body", "body", "body"),
        ("ground", "ground", "ground"),
        ("edge", "ground", "eye"),
        ("reply", "eye", "ground"),
        ("wide", "wide", "wide"),
        ("plus", "plus", "plus"),
    ):
        if name == "body" and split != "strict":
            continue
        opening = edges(left)
        law = np.zeros((len(s), 50, 4), "f")
        law[r, j] = opening[r, j, None] * responses(right)
        yield name, opening, law


def main():
    a = read()
    z = sample()
    d = development()[0]
    s, h, u = [a[k] for k in ("s", "h", "u")]
    _, x, y, plan = context(z, d, s, h, u)
    rows = []
    with np.load(EDGE) as e, np.load(FILE) as f, np.load(OPEN) as start, np.load(RESPONSE) as old:
        pair, slot, trade, live = [e[k] for k in ("pair", "slot", "trade", "live")]
        path = np.where(pair == 50, 0, 1 + (pair >= 25).astype(int)) + trade * 2
        ids, r = np.unique(z["r"][s], return_inverse=True)
        choice = live[np.arange(len(s))[:, None], R[pair.clip(max=49)]].sum(1) > 1
        support = units(dict(r=ids), r, dict(trade=trade, choice=trade & choice))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            direct, board = integrate(x, y, (tr[:, s], te[:, s]), path, 5)
            joint, identity = {}, {}
            odds = {"direct": ((direct - y) ** 2)[:, None]}
            for name, p, law in models(f, old, start, split, s):
                j, identity[name] = metrics(law, pair, slot, trade)
                joint[name] = np.c_[j, p.argmax(1) != pair]
                mass = law.sum(2)
                diff = p[:, :50] - mass
                cells = np.c_[
                    p[:, 50], diff[:, :25].sum(1), diff[:, 25:].sum(1), mass[:, :25].sum(1), mass[:, 25:].sum(1)
                ]
                odds[name] = (((cells * board).sum(1) - y) ** 2)[:, None]
                top = law.reshape(len(s), -1).argmax(1)
                prob = law.reshape(len(s), -1).max(1)
                for cut in (0.1, 0.15, 0.2):
                    pick = first(a, z, prob, cut, h >= 0)
                    good = pick[trade[pick] & (top[pick] == 4 * pair[pick] + slot[pick])]
                    rows.append(
                        dict(
                            panel="first",
                            scope="all",
                            design=name,
                            split=split,
                            n=len(pick),
                            cut=cut,
                            expected=prob[pick].mean(),
                            hits=len(good),
                            lead=np.median(a["first"][good]) if len(good) else np.nan,
                            reply=np.median(a["reply"][good]) if len(good) else np.nan,
                        )
                    )
            for ref in ("eye", "plus"):
                score(rows, d, plan, split, "joint", joint, ["log", "binary", "brier", "trade", "error"], ref)
                score(
                    rows,
                    d,
                    support,
                    split,
                    "identity",
                    identity,
                    ["log", "return_log", "triple_error", "pair_error", "return_error"],
                    ref,
                )
                score(rows, d, plan, split, "win", odds, ["win"], ref)
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

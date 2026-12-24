"""Attribute the response and measure forecast decay before an engagement."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurdata16 import OUT
from crocoiteeuclasespurfield16 import relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)

    r = n["r"]

    a = read("data")

    trade = a["trade"] > 0

    with np.load(store("field")) as field:
        i = field["i"]

    reply = read("reply")
    net = read("choice")
    obs = reply["true"]

    def total(p):
        return np.bincount(i, weights=p)

    res = read("rescue")
    sel = res["sel"]
    rows = []
    for split in SPLITS:
        k = split + "_"
        vals = {}
        for name in ["base", "motion", "view", "lag", "swap", "action", "wrong"]:
            p = res[k + name]
            pred = p[:, 1:].argmax(1)
            miss = 1.0 - res["label"][np.arange(len(sel)), 1 + pred]
            vals[name] = np.c_[
                (p[:, 0] - (~trade[sel])) ** 2,
                ((p - res["label"]) ** 2).sum(1),
                miss,
                total((net[k + name] - obs) ** 2)[sel],
            ]
        for scope, mask in dict(
            all=sel >= 0,
            choice=trade[sel] & (res["mask"].sum(1) >= 3),
            fast=a["kill"][sel] <= 32,
            late=a["kill"][sel] > 64,
        ).items():
            sub = {key: v[:, 2:3] if scope == "choice" else v[:, [0, 1, 3]] for key, v in vals.items()}
            compare(
                rows,
                d,
                r[sel],
                mask,
                0,
                scope,
                split,
                sub,
                [
                    ("motion", "base"),
                    ("view", "motion"),
                    ("view", "lag"),
                    ("view", "swap"),
                    ("action", "view"),
                    ("action", "wrong"),
                ],
                ["miss"] if scope == "choice" else ["trade", "responder", "opening"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespurwho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

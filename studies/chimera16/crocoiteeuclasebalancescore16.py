"""Matched held clocks, signed and unsigned errors."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasebalancedata16 import FILE, SEEDS, SIDE
from crocoiteeuclasebalancenet16 import FILE as NET
from crocoiteeuclasebalancenet16 import development, sample
from scipy.special import expit


def models(a, b, key):
    bank = {mode: a[key + mode] for mode in ("base", "strong", "both")}
    for name in ("side", "tilt", "actor", "mix", "light"):
        bank[name] = np.stack([b[key + name + str(seed)] for seed in SEEDS])
    return bank


def pack(a, p):
    v = np.zeros_like(a["hp"])
    v[a["t"], a["u"]] = p
    return v * a["hp"]


def local(err, graph):
    return ((err[:, :, None] * err[:, None, :]) * graph).sum((1, 2))


def measures(actual, p, graph, base, win):
    e = actual - p
    err = e * SIDE
    swing = err.sum(1) ** 2
    volume = e.sum(1) ** 2
    actor = (e**2).sum(1)
    within = (swing + volume) / 2 - actor
    opposing = (swing - volume) / 2
    component = local(err, graph)
    volume_local = local(e, graph)
    price = (expit(base - p @ SIDE) - win) ** 2
    return np.c_[swing, volume, actor, within, opposing, component, volume_local, price]


NAMES = ["swing", "volume", "actor", "within", "opposing", "local", "local_volume", "win"]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(NET) as b:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, quiet=a["duels"] == 0, active=a["duels"] > 0, several=a["duels"] > 1))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            bank = models(a, b, key)
            pred = {k: pack(a, x.mean(0)[:, 0]) for k, x in bank.items()}
            pred["zero"] = np.zeros_like(a["hp"])
            truth = a["actual"]
            costs = {k: measures(truth, v, a["project"], a[key + "combat"], a["win"]) for k, v in pred.items()}
            for ref in ("base", "strong"):
                score(rows, d, plan if ref == "base" else {"all": plan["all"]}, split, ref, costs, NAMES, ref)
            for i, seed in enumerate(SEEDS):
                losses = {
                    k: measures(truth, pack(a, x[i, :, 0]), a["project"], a[key + "combat"], a["win"])[:, :3]
                    for k, x in bank.items()
                }
                score(rows, d, {"all": plan["all"]}, split, str(seed), losses, NAMES[:3], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebalancescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

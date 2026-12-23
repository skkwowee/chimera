"""Hold unordered matchup mass fixed. Separate pair diagnostics from full prospective scoring."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import losses, score, units
from crocoiteeuclasefoamtime16 import ember
from crocoiteeuclaseglintrate16 import store as glint
from crocoiteeuclasehingeduel16 import OUT, SPLITS, G, R, T, V, labels, load, store
from scipy.special import expit, logit


def unpack(p):
    m = p[:, T] + p[:, R]
    return m, p[:, T] / m.clip(1e-16)


def pack(m, p):
    a = np.zeros((len(m), 50))
    a[:, T] = m * p
    a[:, R] = m * (1 - p)
    np.testing.assert_allclose(a.sum(1), m.sum(1), atol=1e-9)
    return a


def directions(split, banks, p):
    key = split + "_"
    m, base = unpack(p)
    yield "glint", base
    yield "coin", np.full_like(base, 0.5)
    for bank in banks:
        for k in bank:
            if k.startswith(key):
                yield k[len(key) :], bank[k]
    for power in (0.5, 0.75, 1.25, 1.5):
        yield "temp" + str(power), expit(power * logit(base.clip(1e-9, 1 - 1e-9)))


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ember("pair")) as f:
        row, j, y = labels(f)
        y = y.astype(float)
        keep = f["keep"]
        truth = f["y"].astype(float)
    with np.load(store("field")) as h:
        age = h["age"]
    g = units(dict(r=ids), r, dict(all=keep))
    met = units(dict(r=ids), r[row], dict(given=row >= 0))
    subsets = units(dict(r=ids), r[row], dict(fresh=age[row] <= 32, old=age[row] > 32))
    rows = []
    with (
        np.load(store("duel")) as a,
        np.load(store("kit")) as c,
        np.load(store("pulse")) as pulse,
        np.load(glint("align")) as net,
        np.load(ember("roll")) as old,
    ):
        for split in SPLITS:
            first = net[split + "_half_first"]
            mass, base = unpack(first)
            total = mass.sum(1)
            vals = {}
            side = {}
            events = {}
            for name, p in [
                *directions(split, [a, c, pulse], first),
                ("previous", unpack(old[split + "_action_first"])[1]),
            ]:
                if p.ndim == 2:
                    q = p[row, j]
                    vals[name] = np.c_[losses(y, q), ((q >= 0.5) != y).astype(float)]
                    pred = pack(mass, p)
                    diff = pred - truth
                    events[name] = np.c_[
                        (diff**2).sum(1), ((diff @ np.eye(10)[V]) ** 2).sum(1), ((diff @ np.eye(10)[G]) ** 2).sum(1)
                    ]
                    prob = (mass * p).sum(1) / total.clip(1e-14)
                else:
                    prob = p
                side[name] = np.c_[losses(y, prob[row]), ((prob[row] >= 0.5) != y).astype(float)]
            for ref in ("glint", "full", "turn"):
                score(rows, d, met, split, "duel", vals, ["brier", "log", "error"], ref)
                score(rows, d, met, split, "side", side, ["brier", "log", "error"], ref)
                score(rows, d, g, split, "read", events, ["pair", "victim", "shooter"], ref)
            small = {
                k: v
                for k, v in vals.items()
                if k in ("glint", "base", "full", "combined", "gunaim", "gunwrong", "gunold")
            }
            score(rows, d, subsets, split, "age", small, ["brier", "log", "error"], "glint")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehingescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Wollastonite. Price first-victim branches and evaluate follow-ups.

Both means at least one casualty on each side. Many means at least
two casualties. Neither implies a trade. Collapse preserves Chain's
player marginals but removes all dependence. Compare one reading
per round as well as overlapping clocks. Series intervals condition
on predictions. Development only.
"""

import numpy as np
import pandas as pd
from bustamiteprice16 import FILE as PRIOR
from bustamiteprice16 import FOCAL, development, e, estimate, g, law, m
from wollastonitenet16 import FILE, labels


def read():
    with np.load(PRIOR) as f:
        z = dict(f)
    with np.load(FOCAL) as f:
        net = {k: f[k] for k in f.files if k.endswith("_real")}
    with np.load(FILE) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        arms = dict(f)
    return z, net, arms


def independent(p, ally):
    none = np.prod(1 - p, 1)
    both = (1 - (1 - p[:, :5]).prod(1)) * (1 - (1 - p[:, 5:]).prod(1))
    single = np.zeros(len(p))
    for i in range(10):
        single += p[:, i] * np.delete(1 - p, i, axis=1).prod(1)
    return p, law(p, ally), both, 1 - none - single


def sequence(v, ally):
    first = v[:, :11].astype(float)
    q = v[:, 11:].reshape(-1, 10, 10)
    p = (q * first[:, 1:, None]).sum(1)
    mass = np.zeros_like(first)
    mass[:, 5] = first[:, 0]
    both = np.zeros(len(p))
    many = np.zeros(len(p))
    for j in range(10):
        h = first[:, j + 1] > 0
        prob = q[h, j].astype(float)
        assert (prob[:, j] == 1).all()
        weight = first[h, j + 1]
        mass[h] += law(prob, ally[h]) * weight[:, None]
        other = prob[:, 5:] if j < 5 else prob[:, :5]
        both[h] += weight * (1 - (1 - other).prod(1))
        prob[:, j] = 0
        many[h] += weight * (1 - (1 - prob).prod(1))
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
    return p, mass, both, many


def main():
    z, net, arms = read()
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    first, dead = labels(z)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    print("both", both.sum(), flush=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        cost = estimate(z, cv, delta)
        variants = {k.split("_")[1]: v for k, v in arms.items() if k.startswith(split + "_")}
        direct = net[split + "_real"]
        scores = {}
        names = []

        def add(key, values, cost=cost, direct=direct, scores=scores):
            p, mass, two, many = values
            assert p[~z["live"]].max() < 1e-6
            win = (mass * cost).sum(1)
            scores[key] = np.c_[
                ((p - dead) ** 2).sum(1) / z["live"].sum(1),
                ((mass - np.eye(11)[delta + 5]) ** 2).sum(1),
                (two - both) ** 2,
                (many - (dead.sum(1) >= 2)) ** 2,
                (win - z["win"]) ** 2,
                ((direct + win) / 2 - z["win"]) ** 2,
            ]

        add("field", independent(z[split + "_stride"][:, 3:40:4].astype(float), ally))
        for k, v in variants.items():
            if k == "marginal":
                add(k, independent(v[:, 11:].astype(float), ally))
            else:
                values = sequence(v, ally)
                add(k, values)
                if k == "chain":
                    add("collapse", independent(values[0], ally))
        names = ["death", "balance", "both", "many", "win", "blend"]
        for scope, i in (
            ("all", np.arange(len(r))),
            ("first", e.first_crossing(z, np.ones(len(r)), 0)),
            ("after", np.flatnonzero(z["first"])),
        ):
            for a, b in (
                ("field", "chain"),
                ("field", "relay"),
                ("marginal", "chain"),
                ("collapse", "chain"),
                ("shared", "chain"),
                ("chain", "relay"),
                ("current", "chain"),
            ):
                if a not in scores:
                    continue
                g.summarize(
                    rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, names, scores[a][i], scores[b][i]
                )
                if a in variants:
                    err = [((variants[k][i, :11] - np.eye(11)[first[i]]) ** 2).sum(1, keepdims=True) for k in (a, b)]
                    g.summarize(rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, ["first_victim"], *err)
        print(split, {k: np.round(v.mean(0), 6).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "wollastonitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

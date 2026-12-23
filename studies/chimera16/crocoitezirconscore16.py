"""Exact follow-up scoring. Ties have no ordered second event."""

import numpy as np
import pandas as pd
from crocoiteberylfollow16 import FILE as FIELD
from crocoiteberylfollow16 import NET, OUT, PEEK, TABLE, candidates, price, project, score, truth, units
from crocoiteberylprice16 import legalize
from crocoitecostnet16 import rotate
from crocoitezirconnet16 import FILE, development, edges, relations, sample
from scipy.special import softmax


def forecast(z, f, field, net, peek, split):
    s = f["s"]
    for b in (field, net, peek):
        np.testing.assert_array_equal(b["s"], s)
    live = z["x"][s, 8, :, 5] > 0
    key = split + "_"
    v = legalize(candidates(field, peek, net, split)["hybrid"], live)
    i, e = np.where(f["valid"])
    valid, kind = relations()
    mask = valid[e] & f["valid"][i]
    group = kind[e]
    first = v[:, 52:].reshape(-1, 50, 6)
    mass = first.sum(2)
    prior = first[i, e]
    target = np.c_[prior[:, 1] + prior[:, 2], prior[:, 3:6], prior[:, 0]]
    target /= target.sum(1, keepdims=True).clip(1e-40)
    perm = rotate(live)
    p, w = edges()

    def adjust(weights):
        prob = np.zeros(mask.shape)
        for k in range(4):
            h = weights * mask * (group == k)
            prob += h * (target[:, k, None] / h.sum(1, keepdims=True).clip(1e-100))
        return np.c_[prob, target[:, 4]]

    def make(mode):
        if mode == "flat":
            return adjust(1.0)
        if mode == "transfer":
            return adjust(mass[i])
        if mode == "wrong":
            donor = perm[:, p] * 5 + perm[:, w] % 5
            return adjust(mass[np.arange(len(s))[:, None], donor][i])
        raw = f[key + ("full" if mode in ("fixed", "blend") else mode)].astype(float)
        logits = raw[i[:, None], np.arange(50), group]
        logits[~mask] = -1000
        q = softmax(np.c_[logits, raw[i, e, 4]], axis=1)
        if mode == "fixed":
            return adjust(q[:, :50])
        if mode == "blend":
            return 0.5 * (q + adjust(mass[i]))
        return q

    return v, i, e, mass[i, e], group, make


def decode(v, i, e, mass, group, q):
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
    edge = q[:, :50] * mass[:, None]
    second = np.zeros((len(v), 50))
    np.add.at(second, i, edge)
    second = np.c_[second, 1 - second.sum(1)]
    # Pooled return mass is only used for path projection.
    joint = np.zeros((len(v), 50, 6))
    joint[i, e, 0] = q[:, 50] * mass
    for k, j in enumerate((1, 3, 4, 5)):
        joint[i, e, j] = (edge * (group == k)).sum(1)
    raw = v.copy()
    raw[:, 52:] = joint.reshape(len(v), -1)
    return edge, second, raw


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
    ):
        s = f["s"]
        ix = np.searchsorted(bank["s"], s)
        np.testing.assert_array_equal(s, bank["s"][ix])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        first = f["firstedge"]
        actual = f["nextedge"]
        ordered = actual < 50
        plans = units(
            dict(r=ids), r, dict(all=s >= 0, first=first < 50, ordered=ordered, clear=z["view"][s, 7].any((1, 2)))
        )
        y = truth(f)
        idx = np.arange(len(s))
        p, w = edges()
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, f, field, net, peek, split)
            pos = np.zeros(len(s), int)
            ok = first[i] == e
            pos[i[ok]] = np.where(ok)[0]
            costs = {}
            diag = {}
            for mode in ("flat", "wrong", "transfer", "fixed", "static", "mute", "silent", "single", "full", "blend"):
                if split != "strict" and mode in ("silent", "single"):
                    continue
                q = make(mode)
                edge, second, raw = decode(v, i, e, mass, group, q)
                hit = second[idx, actual]
                at = pos, actual.clip(max=49)
                sq = np.bincount(i, weights=(edge**2).sum(1), minlength=len(s))
                joint = sq + ordered - 2 * edge[at] * ordered + (second[:, 50] - ~ordered) ** 2
                path = project(raw, f["feed"])["path"]
                win = price(bank[split][ix], path, bank["illegal"][ix])

                def risk(slot, second=second):
                    basis = np.eye(11)[np.r_[slot, 10]]
                    return ((second @ basis - basis[actual]) ** 2).sum(1)

                costs[mode] = np.c_[
                    1 - 2 * hit + (second**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    joint,
                    risk(p),
                    risk(w),
                    (second[:, 50] - ~ordered) ** 2,
                    ((path - y["path"]) ** 2).sum(1),
                    (win - bank["y"][ix]) ** 2,
                ]
                cond = q[pos]
                rank = cond[:, :50] / cond[:, :50].sum(1, keepdims=True).clip(1e-50)
                diag[mode] = np.c_[
                    1 - 2 * cond[idx, actual] + (cond**2).sum(1),
                    1 - 2 * rank[idx, actual.clip(max=49)] + (rank**2).sum(1),
                    rank.argmax(1) != actual,
                ]
            for ref in ("transfer", "full"):
                score(
                    rows,
                    d,
                    {k: plans[k] for k in ("all", "clear")},
                    split,
                    "board",
                    costs,
                    ["second", "log", "joint", "killer", "victim", "occurs", "path", "win"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"first": plans["first"]},
                    split,
                    "givenfirst",
                    {k: v[:, :1] for k, v in diag.items()},
                    ["second"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"ordered": plans["ordered"]},
                    split,
                    "giventwo",
                    {k: v[:, 1:] for k, v in diag.items()},
                    ["rank", "error"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Estimate imminent return fire, survival, trade-like chains and winner with shared folds."""

import numpy as np
import torch
from crocoiteeuclasecordforecast16 import gpu
from crocoiteeuclasejoltteam16 import weights
from crocoiteeuclaseknellprice16 import OUT, SPLITS, load, store


def data():
    b, z, d, _ = load()
    with np.load(store("race")) as a:
        v = dict(a)
    s = v["source"]
    u = b["s"][s]
    r = z["r"][u].astype(np.int64)
    read = z["t"][u] + 32 + v["delay"]
    key = r * 10**7 + read
    idx = np.unique(key, return_index=True)[1]
    v = {k: x[idx] for k, x in v.items()}
    s = s[idx]
    v["r"] = r[idx]
    v["read"] = read[idx]
    # Kill outcomes use the same positive gun-death clock as Drift.
    with np.load(OUT / "popfire-local.npz") as a:
        rid, t, g, h, gun, kind, _ = a["events"].T
    good = (kind == 1) & (gun == 1) & (g >= 0) & (h >= 0) & (g < 10) & (h < 10) & (g // 5 != h // 5)
    keys = (rid[good].astype(np.int64) * 100 + h[good]) * 10**7 + t[good]
    order = np.argsort(keys)
    keys = np.r_[keys[order], 10**17]
    actor = np.r_[g[good][order], -1]

    def death(slot):
        q = (v["r"] * 100 + slot) * 10**7 + v["read"]
        j = np.searchsorted(keys, q, "right")
        return keys[j] - q, actor[j]

    ta, _ = death(v["g"])
    tv, who = death(v["v"])
    horizon = np.minimum(192, z["remaining"][b["s"][s]] - 32 - v["delay"])
    chain = (tv < ta) & (ta <= horizon) & (who == v["g"])
    winner = b["win"][s] == (v["v"] < 5)
    v["targets"] = np.c_[tv <= horizon, ta <= horizon, chain, winner].astype(float)
    v["roles"] = np.eye(7)[v["label"]]
    v["tempo"] = np.eye(4)[np.searchsorted([16, 32, 96], v["time"])]
    return b, d, v


def designs(v):
    x = v["stock"]
    yield "stock", x
    yield "walk", np.c_[x, v["walk"]]
    a = np.c_[x, v["activity"]]
    yield "act", a
    yield "sight", np.c_[a, v["geo"]]
    yield "rotate", np.c_[a, v["rotate"]]
    yield "event", np.c_[a, v["ordered"][:, :-1]]
    for k in ("ordered", "wrong", "reverse"):
        yield k, np.c_[a, v["geo"], v[k]]


def fit(x, y, tr, te, pen=250):
    result = np.zeros((len(x), x.shape[1] + 1, y.shape[1]))
    x, y = gpu(x), gpu(y)
    for start in range(0, len(tr), 16):
        m = gpu(tr[start : start + 16])
        n = m.sum(1, keepdim=True)
        mx = m @ x / n
        my = m @ y / n
        gram = x.T @ (m[:, :, None] * x) - (n * mx)[:, :, None] * mx[:, None]
        rhs = x.T @ (m[:, :, None] * y) - (n * mx)[:, :, None] * my[:, None]
        penalty = pen * (gram.diagonal(dim1=1, dim2=2) / n).clamp_min(0.0025)
        w = torch.linalg.solve(gram + torch.diag_embed(penalty), rhs)
        coeff = torch.cat([my[:, None] - mx[:, None] @ w, w], 1).cpu().numpy()
        i, j = np.where(te[start : start + 16])
        result[j] = coeff[i]
    return result


def prob(q):
    a = q.clip(0.001)
    return a / a.sum(1, keepdims=True)


def train(b, v, split, mode="round"):
    s = v["source"]
    tr = b[split + "_tr"][:, s].astype(float)
    te = b[split + "_te"][:, s]
    if mode == "round":
        tr *= weights(v["r"])
    if mode == "away":
        tr *= v["delay"] != 192
    tr *= len(s) / tr.sum(1, keepdims=True)
    assert (te.sum(0) == 1).all() and not (tr * te).any()
    return tr, te


def main():
    b, d, v = data()
    y = np.c_[v["roles"], v["tempo"], v["targets"]]
    print(len(y), len(np.unique(v["r"])), y.sum(0))
    out = {}
    for split in SPLITS:
        for name, x in designs(v):
            for mode in ("round", "away", "read") if name in ("stock", "act", "ordered") else ("round",):
                tr, te = train(b, v, split, mode)
                design = np.c_[np.ones(len(x)), x]
                q = (design[:, :, None] * fit(x, y, tr, te)).sum(1)
                tag = split + "_" + name + "_" + mode
                out[tag] = np.c_[prob(q[:, :7]), prob(q[:, 7:11]), q[:, 11:].clip(0, 1)]
                if mode != "round":
                    continue
                for key in ("roles", "tempo"):
                    basis = v[key]
                    w = fit(np.c_[x, basis], v["targets"], tr, te)
                    a = (design[:, :, None] * w[:, : design.shape[1]]).sum(1)
                    out[tag + "_" + key] = (a[:, None] + w[:, design.shape[1] :]).clip(0, 1)
        print(split)
    np.savez(store("answer"), **out)


if __name__ == "__main__":
    main()

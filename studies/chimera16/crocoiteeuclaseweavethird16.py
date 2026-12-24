"""Forecast which surviving teammate returns the kill, including no return."""

import numpy as np
import torch
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclaseweavechoice16 import gpu, solve
from crocoiteeuclaseweavedata16 import data, folds, read, store

TAGS = ["pair", "space", "now", "wrong", "old", "fixed", "moved", "sound", "other", "damage", "change"]


def past(h):
    rr, t, a, v, _, kind, hp = events()
    legal = (kind == 0) & (hp > 0) & (a >= 0) & (v >= 0) & (a < 10) & (v < 10) & (a // 5 != v // 5)

    def key(r, a, v, t):
        return (r.astype(np.int64) * 100 + a * 10 + v) * 10**7 + t

    hits = np.sort(key(rr, a, v, t)[legal])
    i, u, v = h["i"], h["u"], h["v"]
    end = key(h["r"][i], u, v, h["tick"][i])
    return np.searchsorted(hits, end, "right") > np.searchsorted(hits, end - 32, "right")


def index(h):
    key = np.full((len(h["r"]), 10, 10), -1)
    key[h["i"], h["u"], h["v"]] = np.arange(len(h["i"]))
    return key


def design(h, z, index, damage, sel):
    i, u, v = [h[k][sel] for k in ["i", "u", "v"]]
    p = v[:, None] // 5 * 5 + np.arange(5)
    alt = index[i[:, None], p, u[:, None]]
    mask = (alt >= 0) & (p != v[:, None])
    a = z["state"][sel]
    base = np.c_[np.ones(len(i)), a[:, :7], a[:, 9], a[:, 14], z["now"][sel, :4]]
    shared = np.broadcast_to(base[:, None], (*p.shape, base.shape[1]))
    gap = h["x"][i[:, None], -1, p, 2:5] - h["x"][i, -1, v, 2:5][:, None]
    sep = np.exp(-np.linalg.norm(gap, axis=2) / 640)
    space = np.dstack([z["state"][alt][:, :, [4, 5, 6, 7, 8, 9]], sep, z["now"][alt][:, :, 4:6]])

    def focus(k):
        return z[k][alt][:, :, :4]

    now = focus("now")
    recent = np.dstack(
        [damage[alt], damage[index[i[:, None], u[:, None], p]], np.broadcast_to(damage[sel, None], p.shape)]
    )
    return (
        mask,
        dict(
            space=space,
            now=now,
            wrong=focus("wrong"),
            old=focus("old"),
            fixed=focus("fixed"),
            moved=focus("moved"),
            sound=z["sound"][alt],
            other=z["other"][alt],
            damage=recent,
            change=np.dstack([now - focus("fixed"), now - focus("moved")]),
        ),
        shared,
    )


def features(parts, tag):
    mask, block, base = parts
    if tag == "pair":
        return base
    if tag == "space":
        return np.dstack([base, block["space"]])
    if tag in ["now", "wrong", "old", "fixed", "moved"]:
        return np.dstack([base, block["space"], block[tag]])
    return np.dstack([base, block["space"], block["now"], block[tag]])


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    sel = np.flatnonzero(z["yes"] & z["allow"])
    i = h["i"][sel]
    damage = past(h)
    parts = design(h, z, index(h), damage, sel)
    mask = parts[0]
    who = h["responder"][i]
    y = (who[:, None] >= 0) & (who[:, None] % 5 == np.arange(5))
    assert not y[~mask].any()
    print("damage", damage.sum(), "responses", y.sum())
    out = {}
    for tag in TAGS:
        x = features(parts, tag)
        a = gpu(np.dstack([x, np.broadcast_to((h["dt"][i] <= 64)[:, None], mask.shape)]))
        a = torch.nn.functional.pad(a, (0, 0, 0, 1))
        mask0 = np.c_[mask, np.ones(len(mask), bool)]
        y0 = np.c_[y, ~y.any(1)]
        for k, tr, _te in folds(b, h["src"]):
            weights = tr[:, i] / np.bincount(h["r"])[h["r"][i]]
            weights *= 1000 / weights.sum(1, keepdims=True)
            out[k + tag] = np.vstack(
                [
                    solve(a, gpu(mask0).bool(), gpu(y0), part)
                    for part in np.array_split(weights, (len(weights) + 15) // 16)
                ]
            )
        print(tag, flush=True)
    np.savez(store("third"), **out)


if __name__ == "__main__":
    main()

"""First subsequent opposing gun death before +96 on the Feed boards.
Outcomes are mutually exclusive. A simultaneous pair is its own class."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, clocks, development, first, g, sample, score
from crocoitecontestvalue16 import m
from crocoitecostnet16 import rotate
from crocoitefrontten16 import degrees, events
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


def target(z):
    idx = np.arange(len(z["p"]))
    x = z["x"][:, 4]
    live = x[:, :, 5] > 0
    s = np.flatnonzero((z["remaining"] > 0) & live[idx, z["p"]] & live[:, :5].any(1) & live[:, 5:].any(1))
    key = z["r"].astype(np.int64) * 10**7 + z["t"]
    order = np.argsort(key)
    times = np.r_[key[order], 10**18, 10**18]
    pos = np.searchsorted(times, key[s], "right")
    gap = times[pos] - key[s]
    stop = np.minimum(96, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    next_ = order[pos.clip(max=len(order) - 1)]
    killer = z["p"][s]
    w, p = z["w"][next_], z["p"][next_]
    # 0 quiet, 1 exact return, 2 repeat kill, 3 ally dies, 4 rival dies elsewhere, 5 tie.
    label = np.select(
        [gap > stop, times[pos] == times[pos + 1], w == killer, p == killer, w // 5 == killer // 5],
        [0, 5, 1, 2, 3],
        default=4,
    )
    return s, label, np.where(label > 0, gap, 999)


def features(z, s):
    x = z["x"][:, 4]
    prev = z["x"][:, 1]
    live = x[:, :, 5] > 0
    p = z["p"]
    i = np.arange(len(p))
    slot = np.arange(10)
    side = slot // 5 == p[:, None] // 5
    rival = live & ~side
    ally = live & side & (slot != p[:, None])
    theta = degrees(x)
    aim = np.exp(-theta / 12) * (x[:, :, 14, None] <= 0)
    view = z["view"][:, 3]
    gap = np.linalg.norm(x[:, :, :3] - x[i, p, None, :3], axis=2)
    clock = (100 * z["r"][:, None].astype(np.int64) + slot) * 10**7 + z["t"][:, None]
    count = events(z)

    def summaries(mat):
        return np.c_[mat.max(1), mat.sum(1)]

    def both(mat):
        return np.c_[summaries(mat[i, :, p]), summaries(mat[i, p])]

    state = np.c_[
        p < 5, x[i, p, 5:8], x[i, p, 8].clip(0, 30), x[i, p, 9:12], x[i, p, 14] > 0, (z["t"] - z["start"]) / 6400
    ]
    for mask in (rival, ally):
        state = np.c_[
            state,
            mask.sum(1),
            (mask * x[:, :, 5]).sum(1),
            (mask * x[:, :, 7]).sum(1),
            summaries(mask * np.exp(-gap / 600)),
            summaries(mask * (aim * view).max(2)),
            summaries(mask * (aim * view).max(1)),
        ]
    current = np.c_[both(view), both(aim * view), both(z["veil"][:, 3]), both(view * np.exp(-degrees(prev) / 12))]

    def history(lo, wrong):
        feats = []
        for key in ("step", "shot", "give", "take"):
            hits = count(key, lo, lo + 16, clock)
            donor = rotate(live) if wrong else np.tile(slot, (len(p), 1))
            v = hits[i[:, None], donor]
            feats.extend([v[i, p], (v * ally).sum(1), (v * rival).sum(1), (v * aim[i, :, p] * rival).sum(1)])
        return np.column_stack(feats)

    def path(m):
        return np.column_stack([both(aim * z["moves"][:, 3, :, :, m, k]) for k in range(3)])

    audio = history(-16, False)
    fake = history(-16, True)
    earlier = history(-32, False)
    moves = path(0)
    rev = path(1)

    def make(mode):
        cue = {"wrong": fake, "prior": earlier}.get(mode, audio)
        return np.c_[
            state, current, (rev if mode == "reverse" else moves) * (mode != "static"), cue * (mode != "mute")
        ][s].astype(float)

    return make


def multinomial(x, y, test, penalty=90):
    def objective(beta):
        b = beta.reshape(x.shape[1], y.shape[1])
        out = log_softmax(x @ b, axis=1)
        grad = x.T @ (np.exp(out) - y)
        grad[1:] += penalty * b[1:]
        return -(out * y).sum() + 0.5 * penalty * (b[1:] ** 2).sum(), grad.ravel()

    prior = np.zeros((x.shape[1], y.shape[1]))
    prior[0] = np.log(y.mean(0).clip(0.0001))
    fit = minimize(objective, prior.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=100, ftol=1e-7))
    assert fit.success, fit.message
    return softmax(test @ fit.x.reshape(prior.shape), axis=1)


def predict(raw, y, cv):
    prob = np.zeros_like(y)
    for train, test in zip(*cv, strict=True):
        xx, st = m.transform(raw, train)
        prob[test] = multinomial(xx, y[train], st(raw[test]))
    return prob


def main():
    z = sample()
    d = development()[0]
    s, label, lag = target(z)
    print(len(s), np.bincount(label), flush=True)
    make = features(z, s)
    plan = clocks(z, s)
    y = np.eye(6)[label]
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        loss = {}
        for mode in ("full", "static", "reverse", "mute", "wrong", "prior"):
            if split != "strict" and mode in ("wrong", "prior", "reverse"):
                continue
            v = predict(make(mode), y, (tr[:, s], te[:, s]))
            loss[mode] = np.c_[((v - y) ** 2).sum(1), (v[:, 1:5] - y[:, 1:5]) ** 2]
            for col in (1, 2):
                for cut in (0.25, 0.4, 0.5, 0.6):
                    j = first(z["r"][s], z["t"][s], v[:, col] >= cut, v[:, col])
                    if not len(j):
                        continue
                    hit = j[label[j] == col]
                    rows.append(
                        dict(
                            panel="call",
                            scope="all",
                            split=split,
                            design=mode,
                            endpoint="reply" if col == 1 else "repeat",
                            cut=cut,
                            n=len(j),
                            forecast=v[j, col].mean(),
                            hits=len(hit),
                            quiet=(label[j] == 0).sum(),
                            reverse=(label[j] == 3 - col).sum(),
                            early=(lag[hit] >= 16).sum(),
                            lead=np.median(lag[hit]) if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.4:
                        for group in (hit[lag[hit] >= 16], j[label[j] == 3 - col], j[label[j] == 0]):
                            for u in group[:1]:
                                k = s[u]
                                print(
                                    col,
                                    d.iloc[z["r"][k]][["demo", "round"]].tolist(),
                                    z["t"][k],
                                    z["w"][k],
                                    z["p"][k],
                                    v[u, col],
                                    label[u],
                                    lag[u],
                                    flush=True,
                                )
        score(rows, d, plan, split, "race", loss, ["sum", "reply", "repeat", "ally", "other"], "full")
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebondrace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

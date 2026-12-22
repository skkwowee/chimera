"""Orpiment. CPU conversion models at fixed 16-state forecasts.

In each training fold reproduce Hemimorphite. Compare side-oriented
resource prices and explicit probabilities of planting or a team
closing the round. Model T chance under plant or no plant and average,
or separate games still open at 20 seconds from early endings.
Conditional coefficients fit training rows only. Held forecasts integrate
the learned distribution of casualties and every objective branch.
Currency, carrier and inventory at impact, sampled health, position
and movement at the reading. No validation or confirmation data.
"""

import time

import numpy as np
from orpimentbank16 import OUT, read
from orpimentfeatures16 import board
from rhodonitecue16 import development, expit, groups, logistic

FILE = OUT / "orpimentprice-replay-local.npz"


def scale(x, v, w=0.5):
    mu = x.mean(0)
    sd = x.std(0).clip(0.025)
    return tuple(w * ((a - mu) / sd).clip(-5, 5) for a in (x, v))


def outcome(x, v, y, penalty=100):
    return expit(v @ logistic(x, y, penalty=penalty))


def fit(z, design, cv, s):
    n = len(z["r"])
    p = np.arange(n)
    t = z["truth"]
    case = z["case"]
    ct = z["j"] >= 5
    won = z["win"].astype(bool)
    plant = case == 0
    before = (case != 4) & ~plant
    old = z["access"]
    basic = z["basic"]
    assets = z["budget"]
    fixed = assets.copy()
    # Orient resource differences toward T and retain known defender count.
    sign = np.where(ct, -1, 1)
    side = np.stack([z["live"][:, :5].sum(1), z["live"][:, 5:].sum(1)], 1)
    side_hp = (z["cur"][:, :, 5] * z["live"]).reshape(n, 2, 5).sum(2)
    hp = side_hp / side.clip(1) / 100
    margin = hp[:, 0] - hp[:, 1]
    current = np.c_[sign, assets[:, 1:3] * sign[:, None], side, side_hp, assets[:, 11:20] * sign[:, None], margin]
    o = design
    results = {}
    for a, b in zip(*cv, strict=True):

        def save(name, q, b=b):
            results.setdefault(name, np.zeros(n))[b] = (q * z[s][b]).sum(1)

        def append(x, u):
            return np.concatenate([x, u], -1)

        def expand(x):
            return np.broadcast_to(x[:, None, :], (len(x), 16, x.shape[1]))

        aa, bb = scale(fixed[a], fixed[b], 1)
        tr, te = scale(old[p[a], t[a]], old[b])
        x = np.c_[np.ones(a.sum()), aa, basic[p[a], t[a]], tr]
        v = append(append(expand(np.c_[np.ones(b.sum()), bb]), basic[b]), te)
        for k, label in (("old", won), ("oldplant", plant)):
            q = outcome(x, v, label[a] ^ ct[a])
            save(k, np.where(ct[b, None], 1 - q, q))
        aa, bb = scale(current[a], current[b], 0.65)
        tr, te = scale(o[p[a], t[a]], o[b], 0.55)
        x = np.c_[np.ones(a.sum()), aa, tr]
        v = append(expand(np.c_[np.ones(b.sum()), bb]), te)
        y = won[a]
        planted = plant[a]
        u = before[a]
        w = outcome(x, v, y)
        q = outcome(x, v, planted)
        save("direct", w)
        save("plant", q)
        save("heavy", outcome(x, v, y, 350))
        # T-oriented repricing with shared slopes and an explicit
        # plant-dependent change in manpower value.
        gap = o[p[a], t[a], 8]
        obs = np.c_[2 * planted, planted * gap, 2 * planted * (abs(gap) < 0.5)]
        beta = logistic(np.c_[x, obs], y, penalty=100)
        base = v @ beta[:-3]
        lead = o[b, :, 8]
        no = expit(base)
        yes = expit(base + 2 * beta[-3] + lead * beta[-2] + 2 * beta[-1] * (abs(lead) < 0.5))
        save("stage", yes * q + no * (1 - q))
        save("known_stage", np.where(plant[b, None], yes, no))
        end = outcome(x[~planted], v, u[~planted])
        terminal = outcome(x[u], v, y[u])
        ongoing = outcome(x[case[a] == 4], v, y[case[a] == 4])
        settled = outcome(x[planted], v, y[planted])
        save("branch", settled * q + (1 - q) * (end * terminal + (1 - end) * ongoing))
        save("separate", q * settled + (1 - q) * outcome(x[~planted], v, y[~planted]))
        save("preempt", (1 - q) * end * terminal)
        save("blocked", (1 - q) * end * (1 - terminal))
        save("open", (1 - q) * (1 - end))
        # Integrate an externally held plant law with side-oriented prices.
        # Store all conditional values for independent evaluation.
        aa, bb = scale(fixed[a], fixed[b], 1)
        tr, te = scale(old[p[a], t[a]], old[b])
        x0 = np.c_[np.ones(a.sum()), aa, basic[p[a], t[a]], tr]
        v0 = append(append(expand(np.c_[np.ones(b.sum()), bb]), basic[b]), te)
        score = sign[a]
        flag = score * planted
        beta = logistic(np.c_[x0, 2 * flag, 2 * planted, flag * gap], y ^ ct[a], penalty=100)
        lead = o[b, :, 8]
        raw = v0 @ beta[:-3]
        take = expit(raw + 2 * sign[b, None] * beta[-3] + 2 * beta[-2] + sign[b, None] * lead * beta[-1])
        leave = expit(raw)
        for key, value in (("yes", take), ("no", leave)):
            results.setdefault(key, np.zeros((n, 16)))[b] = np.where(ct[b, None], 1 - value, value)
        # Narrower direct features intended to reduce overfitting.
        for tag, pos in [("power", 32), ("simple", 16)]:
            save(tag, outcome(x[:, : pos + 1 + aa.shape[-1]], v[:, :, : pos + 1 + aa.shape[-1]], y))
    np.testing.assert_allclose(sum(results[k] for k in ("plant", "open", "preempt", "blocked")), 1, atol=1e-7)
    return results


def main():
    z = read()
    d = development()[0]
    x = board(z, "race")
    save = {k: z[k] for k in ("r", "tick")}
    for s, cv in groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])):
        start = time.monotonic()
        out = fit(z, x, cv, s)
        if s == "strict":
            np.testing.assert_allclose(np.c_[out["oldplant"], out["old"]], z["baseline"], atol=1.0e-7)
        save.update({s + "_" + k: v for k, v in out.items()})
        print(
            s,
            round(time.monotonic() - start, 1),
            {
                k: round(float(((v - ((z["case"] == 0) if "plant" in k else z["win"])) ** 2).mean()), 6)
                for k, v in out.items()
                if k not in ("preempt", "blocked", "open", "yes", "no")
            },
            flush=True,
        )
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()

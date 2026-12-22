"""Dioptase. Will either side have the selected site to itself?

Primary: strict impact injured-side win Brier of Access vs Timer.
For each potential 2-second casualty set, predict whether neither,
only the injured side, only the shooter side or both have a surviving
player within 650 radar route units. Use the nearer site to the current
T carrier. Without one choose the site with greater total current T
access. This is a spectator proxy, not proof of visibility or intent.
The future label uses the last sampled location through +128 or end
for each survivor (five missing records use impact); actual casualties and locations are never predictors.

Estimate arrival conditional on survival inside each training fold,
partially pooled by distance, side and approach over the prior half
second, with carrier and fight participation. Assume independence
given the death set. Combine Bastnasite Learn within-count identity
weights with Monazite Timer casualty counts. Reprice each Bayberry
count via half the log odds contrast between matched training fits,
with and without the simulated occupancy status. Include initial local
balance in both. No fitted stage consumes held predictions.
Still refits without motion. Reverse negates the test approach and
Swap rotates only the test approach among live teammates.
Uniform keeps death counts but draws losses uniformly among
living teammates. Frozen holds current positions for each survivor.
Ablations share the same trained win parameters. Access probability
uses the full four-class Brier. Fixed series intervals, not adjusted
for development selection or retraining. No reserved rounds.
"""

import numpy as np
import pandas as pd
from allanitenet16 import MATRIX, SETS, SPLIT, align, lines
from allanitescore16 import OUT, boot, groups, v
from bastnasitebay16 import path
from bastnasitevalue16 import prepare
from grovegrid16 import routes
from monazitenet16 import path as timer
from scipy.special import expit, logit


def sample(z):
    t = z["t"]
    n = len(t["r"])
    row = np.arange(n)
    ix = row[:, None]
    slot = t["order"]
    with np.load(v.CACHE) as f:
        np.testing.assert_array_equal(f["tick"], t["clock"])
        hand = f["fields"][ix, slot, 0] & t["live"]
    with np.load(OUT / "refugegrid-local.npz") as f:
        e = t["e"]
        np.testing.assert_array_equal(t["clock"], f["tick"][e])
        off = f["off"]
        k = off.searchsorted(np.minimum(128, f["remaining"][e]), side="right") - 1
        x = f["x"][e, k]
        later = x[ix, slot, :3]
        check = x[ix, slot, 5] > 0
    live = t["live"]
    survive = live & ~z["loss"].astype(bool)
    # Rare missing poses at a death boundary reuse the impact position.
    missing = survive & ~check
    later = np.where(missing[..., None], t["pos"][:, :, 3, :3], later)
    print("missing retained", missing.sum(), flush=True)
    # Dijkstra map distances independent for each point, future rows labels only.
    xyz = np.stack([t["pos"][:, :, 0, :3], t["pos"][:, :, 3, :3], later], 1)
    dist = routes(z["d"], t["r"], xyz)
    np.testing.assert_allclose(dist[:, 1], z["dist"].transpose(0, 2, 1)[ix, slot], atol=0.01)
    attack = (slot < 5) & live
    access = np.exp(-dist[:, 1] / 650)
    nearest = (dist[:, 1] * hand[..., None]).sum(1).argmin(1)
    primary = (access * attack[..., None]).sum(1).argmax(1)
    site = np.where(hand.any(1), nearest, primary)
    pre, now, target = dist[row, :, :, site].transpose(1, 0, 2)
    motion = np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=2).clip(0, 125)
    approach = (pre - now).clip(-motion, motion)
    current = (now <= 650) & live
    after = target <= 650
    arrived = survive & after
    a, b = arrived.reshape(n, 2, 5).any(2).T
    label = a.astype(int) + 2 * b
    # Nested empirical-Bayes bins. Let the child's parent handle sparse cells.
    close = np.digitize(now, np.arange(150, 1276, 75))
    phase = np.digitize(approach, [-55, -10, 10, 55])
    power = (t["roles"][:, :, :2].any(2)).astype(int)
    actor = power + hand * 2
    side = (slot >= 5).astype(int)

    def terms(trend):
        base = close * 2 + side
        return [close, base, base * 5 + trend, (base * 5 + trend) * 4 + actor]

    base = close * 2 + side
    design = dict(
        access=terms(phase),
        still=[close, base, base * 4 + actor],
        reverse=terms(4 - phase),
        swap=terms(phase[ix, z["peer"]]),
    )

    def team(p):
        return (live * p).reshape(n, 2, 5).sum(2)

    active = team(current)
    front = team(np.exp(-now / 650))
    tight = team(abs(now - 650) < 350)
    context = np.c_[
        active, active > 0, front, tight, team(approach / 125), team(approach / 125 * np.exp(-abs(now - 650) / 400))
    ]
    return dict(
        ctx=context,
        label=label,
        arrived=arrived,
        live=live,
        design=design,
        current=current,
        survive=survive,
        tight=tight.sum(1) > 0,
        now=now,
        target=target,
        site=site,
        approach=approach,
    )


def estimate(x, tr, te):
    # Estimate frequency of future local presence among observed survivors.
    train = x["survive"] & tr[:, None]
    y = x["arrived"][train]
    out = {}
    for key, levels in x["design"].items():
        q = 0.5
        for j, bin in enumerate(levels):
            a = (x["design"]["access"][j] if key in ("swap", "reverse") else bin)[train]
            denom = np.bincount(a, minlength=1024)
            num = np.bincount(a, y, minlength=1024)
            tau = [2, 100, 35, 30][j]
            q = (num[bin[te]] + tau * q) / (denom[bin[te]] + tau)
        out[key] = q * x["live"][te]
    return out


def tariffs(z, s, x):
    n = len(z["r"])
    _, _, ctx, state, grid, _ = prepare(z)
    ctx = np.c_[ctx, x["ctx"]]
    arrival = {k: np.zeros((n, 10)) for k in x["design"]}
    change = np.zeros((n, 36, 4))
    direct = np.zeros((n, 36))
    obs = grid[np.arange(n), state]
    class_x = np.eye(4) * 3
    label = x["label"]
    d, r, y = z["d"], z["r"], z["y"]
    split, held = v.splits(d, z["t"], s)
    train, test = v.folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for h, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        a, b = tr[r], te[r]
        np.testing.assert_array_equal(split[h], a)
        np.testing.assert_array_equal(held[h], b)
        for k, val in estimate(x, a, b).items():
            arrival[k][b] = val
        prior = v.offset(z, tr, False)
        u = v.intercept(v.design(ctx, a))
        matrix = np.c_[u[a], obs[a]]
        beta = v.fit(matrix, y[a], 300, prior[a])
        extra = v.fit(np.c_[matrix, class_x[label[a]]], y[a], 300, prior[a])

        def price(w, b=b, u=u, prior=prior):
            return (prior[b] + u[b] @ w[: -grid.shape[2]])[:, None] + grid[b] @ w[-grid.shape[2] :]

        direct[b] = price(beta)
        change[b] = (price(extra[:-4]) - direct[b])[:, :, None] + class_x @ extra[-4:]
        np.testing.assert_allclose(
            change[b, np.zeros(b.sum(), int), 0],
            u[b] @ (extra[: u.shape[1]] - beta[: u.shape[1]]) + 3 * extra[-4],
            atol=1.0e-6,
        )
    arrival["frozen"] = x["current"].astype(float)
    arrival["uniform"] = arrival["access"]
    return arrival, direct, change


def joint(p, weights):
    # Columns 0:5 correspond to the least significant bits, injured side.
    stay = 1 - SETS[:32, :5]
    miss = [np.prod(1 - p[:, None, j : j + 5] * stay[None], 2) for j in [0, 5]]
    a, b = miss
    basis = np.eye(6)[SETS[:32, :5].sum(1).astype(int)]
    mat = weights.reshape(-1, 32, 32)

    def collapse(m):
        return (basis.T @ m @ basis).reshape(len(p), 36)

    neither = collapse(mat * b[:, :, None] * a[:, None])
    empty_a = collapse(mat * a[:, None])
    empty_b = collapse(mat * b[:, :, None])
    return np.stack([neither, empty_b - neither, empty_a - neither, collapse(mat) - empty_a - empty_b + neither], 2)


def panel(z, s, x):
    t = z["t"]
    with np.load(timer(s, "timer")) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        counts = f["count"].astype(float)
    with np.load(path(s)) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        price = f["cost"]
    with np.load(OUT / f"monazitegun-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        law = f["law"].astype(float)
    # Weight only the feasible sets in both laws.
    counts /= counts.sum(1, keepdims=True)
    arrival, direct, change = tariffs(z, s, x)
    outcome = dict(timer=(counts * price).sum(1), matched=(counts * expit(direct)).sum(1))
    q = {}
    base = logit(price.clip(1.0e-9, 1 - 1.0e-9))
    for key, pos in arrival.items():
        chunks = []
        for start in range(0, len(law), 512):
            b = slice(start, start + 512)
            w = law[b]
            if key == "uniform":
                w = ((~t["live"][b]).astype(float) @ SETS.T == 0).astype(float)
            mass = w @ MATRIX
            assert (counts[b] * (mass == 0)).sum(1).max() < 1.0e-7
            cond = joint(pos[b], w)
            chunks.append(cond * (counts[b] / mass.clip(1.0e-80))[..., None])
        j = np.concatenate(chunks)
        np.testing.assert_allclose(j.sum(2), counts, atol=1.0e-7)
        assert j.min() > -1.0e-7
        q[key] = j.sum(1)
        outcome[key] = (j * expit(base[..., None] + 0.5 * change)).sum((1, 2))
        if key == "access":
            outcome["adjusted"] = (j * expit(direct[..., None] + change)).sum((1, 2))
    return dict(local=q, win=outcome)


def main():
    z = v.setup()
    z["mask"] = lines(align(z["t"]), "active").astype(bool)
    x = sample(z)
    g = groups(z)
    masks = {k: g[k] for k in ["all", "first_all", "multiple", "active"]}
    masks.update(border=np.flatnonzero(x["tight"]), carried=np.flatnonzero(z["carried"]))
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        result = panel(z, s, x)
        q = result["local"]
        direction = q["access"][:, 1:3].argmax(1) + 1
        prob = q["access"][:, 1:3].max(1)
        empty = ~x["current"].any(1)
        at = np.flatnonzero(empty & (prob >= 0.5))
        if len(at):
            i = at[v.first(z["r"][at], z["t"]["clock"][at], prob[at])]
            truth = x["label"][i] == direction[i]
            other = q["still"][i, direction[i]]
            target = prob[i]
            gain = (truth - other) ** 2 - (truth - target) ** 2
            rows.append(
                dict(
                    split=s,
                    scope="vacant_first",
                    task="call",
                    model="access",
                    ref="still",
                    n=len(i),
                    score=((truth - target) ** 2).mean(),
                    base=((truth - other) ** 2).mean(),
                    shift=abs(target - other).mean(),
                    **boot(z, i)(gain),
                    eligible_rounds=np.unique(z["r"][empty]).size,
                    correct=truth.sum(),
                    pred=target.mean(),
                    still=other.mean(),
                    neither=(x["label"][i] == 0).sum(),
                    both=(x["label"][i] == 3).sum(),
                )
            )
            print("calls", s, len(i), truth.sum(), target.mean(), other.mean(), flush=True)
        for task, p in result.items():
            y = z["y"][:, None] if task == "win" else np.eye(4)[x["label"]]
            err = {key: ((val.reshape(y.shape) - y) ** 2).sum(1) for key, val in p.items()}
            for name, i in masks.items():
                refs = [("access", key) for key in ["still", "reverse", "swap", "uniform", "frozen"]]
                if task == "win":
                    refs.extend([("access", "timer"), ("adjusted", "matched")])
                for model, ref in refs:
                    if name not in ["all", "first_all"] and s != "strict":
                        continue
                    old, new = err[ref][i], err[model][i]
                    a = p[model].reshape(y.shape)[i]
                    b = p[ref].reshape(y.shape)[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=name,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(i),
                            score=new.mean(),
                            base=old.mean(),
                            shift=abs(a - b).mean(),
                            **stats[name](old - new),
                        )
                    )
        print(
            s,
            [(task, k, round(float(v.mean()), 5)) for task, p in result.items() for k, v in p.items() if task == "win"],
            flush=True,
        )
        if s == "strict":
            q = result["local"]
            for k in [
                np.argmax(abs(q["access"] - q["still"]).max(1)),
                np.argmax(abs(result["win"]["access"] - result["win"]["timer"])),
            ]:
                print(
                    "case",
                    k,
                    z["d"].iloc[z["r"][k]][["series", "demo", "round"]],
                    z["t"]["clock"][k],
                    x["site"][k],
                    z["t"]["order"][k],
                    z["t"]["i"][k],
                    z["t"]["j"][k],
                    z["side"][k],
                    z["y"][k],
                    x["label"][k],
                    x["now"][k].round(),
                    x["approach"][k].round(),
                    x["target"][k].round(),
                    x["survive"][k],
                    q["access"][k],
                    q["still"][k],
                    result["win"]["timer"][k],
                    result["win"]["access"][k],
                    flush=True,
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dioptasevalue.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()

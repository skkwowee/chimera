"""Hemimorphite. Which team can bring surviving strength to either site?

Development-only spectator replay on Scorodite's 7,201 quarter-second
updates. The round is active and preplant and both duelists survived
through the forecast tick. Estimate the wounded team's round chance,
and separately a plant within 20 seconds. Retain all short rounds.
Order training and evaluation by the existing strict, team and map
refits. First is the first eligible wound in each round, breaking ties
by victim slot. Other wounds may overlap. Resample whole series, with
fits fixed. No reserve or external data used.

Keep the Scorodite 16-state law exactly fixed. Given a loss outside the
duel remove one unit of mass uniformly across that side's living other
players. Forecast possible surviving resources and access on every
branch, then average with held probabilities. Equipment and C4 are
frozen at injury, status and movement use no later than the update.
A carrier who has fallen contributes no current carrier signal
to added pressure. Ground C4 is not located.
The linear projection uses the last quarter second, capped to
one second at 250 units per second. Nearest static map nodes estimate
directed site access, falling back to straight lines. These are
geometric opportunities, not actual paths, sound or intent.

Primary contrast on all strict clocks is Forward vs Scorodite Compact
for round Brier. Isolate the roles of resources, static access, motion,
swapping CT sites and reassigning player strength and C4 within teams.
Other models and subgroups are exploratory. Realized casualties choose
training rows only. Plant is a separate prediction target. Invert the
plant indicator for CT victims during fitting to match the covariate
orientation and convert back to plant probability before evaluation.
Direct fits the current resources and pressure without a casualty head.
Present prices losses while freezing resources and pressure at current
strength. In the strict panel also test the same conditional fits with
Scorodite's previously fitted 50/50 GPU and CPU pair forecasts.
Fixed holds resources constant without adding site features. Shift
projects living teammates' velocities from the original player's pose.
Alerts take the first threshold crossing in each round for planting
within 20 seconds. Lead is time from alert to plant on successes.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from radargrid16 import graph, routes, sites
from scipy.special import expit
from scoroditevalue16 import BITS, OUT, SLOT, blocks, data, fit, groups, intervals, logistic

CASES = np.arange(16)
PAIR, OTHER = BITS[CASES % 4], BITS[CASES // 4]


def grid(z):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    now = z["cur"][..., :3]
    old = z["now"][..., :3]
    v = (now - old) * 4
    v *= 250 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=250)
    peer = rotate(z["live"])
    u = np.arange(len(v))[:, None]
    probes = np.stack([old, now, now + v, now - v, now + v[u, peer]], axis=1)
    out = np.zeros((len(old), 5, 2, 10))
    for m, idx in z["frame"].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        for k, ids in enumerate(sites(m, tree.data, meta["de_" + m])):
            out[idx, :, k] = routes(tree, adj, ids, probes[idx])[0][..., 0]
    t = z["live"]
    np.testing.assert_allclose(out[:, 0] * t[:, None], z["dist"] * t[:, None], atol=0.002)
    assert np.isfinite(out).all()
    return out


def likelihood(z, feat, cv, pair):
    # Scorodite Full's two other-loss marginals.
    _, static, forms, _ = feat
    shape = static.shape[:2]
    cov = np.concatenate(
        [
            static,
            forms["full"],
            np.broadcast_to((z["j"] < 5)[:, None, None], (*shape, 1)),
            np.broadcast_to(np.array([0, 1])[None, :, None], (*shape, 1)),
        ],
        axis=2,
    )
    risk = z["size"] > 1
    p = np.zeros(shape)
    for tr, te in zip(*cv, strict=True):
        train = tr[:, None] & risk
        test = te[:, None] & risk
        x = cov[train]
        mu = x.mean(0)
        sd = x.std(0).clip(min=0.025)
        xy = np.c_[np.ones(len(x)), ((x - mu) / sd).clip(-5, 5)]
        h = cov[test]
        obs = np.c_[np.ones(len(h)), ((h - mu) / sd).clip(-5, 5)]
        p[test] = expit(obs @ logistic(xy, z["lost"][train], penalty=100))
    a, b = p.T
    rest = np.c_[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
    w = pair[:, CASES % 4] * rest[:, CASES // 4]
    np.testing.assert_allclose(w.sum(1), 1)
    return w, rest


def branches(z):
    # Pair columns wound then shooter. Outside losses remove at most one per side.
    bits = np.array([1, 2])
    truth = (z["pair"] <= 128) @ bits + 4 * (z["lost"] @ bits)
    live = z["live"].astype(float)
    endpoints = np.stack([z["j"][:, None] == SLOT, z["i"][:, None] == SLOT], 1)
    free = z["other"][:, None] & z["team"]
    weight = free / free.sum(2, keepdims=True).clip(1)
    remain = live[:, None] - (PAIR @ endpoints.astype(float)) - (OTHER @ weight)
    count = z["size"][:, None] - (PAIR + OTHER)[None]
    valid = (OTHER[None] < z["size"][:, None]).all(2)
    assert valid[np.arange(len(live)), truth].all()
    np.testing.assert_allclose((remain[:, :, None] * z["team"][:, None]).sum(3)[valid], count[valid])
    change = count[:, :, 0] - count[:, :, 1]
    basic = np.concatenate(
        [
            2 * change[..., None],
            5 * change[..., None] / count.sum(2, keepdims=True).clip(1),
            3 * (count <= 0),
            np.broadcast_to(np.c_[3 * np.eye(4)[CASES % 4], 3 * OTHER], (*count.shape[:2], 6)),
        ],
        2,
    )
    return truth, remain, basic, valid


def force(z, rem):
    x = z["cur"]
    k = z["kit"]
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    rifle = k[:, :, 6:10].sum(2) > 0
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    material = 0.35 + 0.24 * hp + 0.10 * (x[:, :, 6] > 0) + 0.13 * rifle + 0.18 * gear.clip(0, 1.2)
    support = material * (0.78 + 0.22 * ready)
    own = 2 * z["own"] - 1

    def edge(v):
        return (rem * (v * own)[:, None]).sum(2)

    def share(v):
        return edge(v) / (rem * v[:, None]).sum(2).clip(0.7)

    features = np.stack(
        [
            share(material),
            edge(material),
            share(hp),
            share(gear),
            edge(rifle),
            edge((hp < 0.30) * rifle),
            edge(k[:, :, 1] + k[:, :, 2]),
            edge(ready),
        ],
        -1,
    )
    return features, support


def pressure(z, rem, f, dist, mode):
    # One estimate per site and scenario, accounting for who might be left.
    path = dist[:, 1]
    if mode == "back":
        path = 0.5 * (path + dist[:, 3])
    elif mode == "shift":
        path = 0.5 * (path + dist[:, 4])
    elif mode != "static":
        path = 0.5 * (path + dist[:, 2])
    if mode == "mirror":
        path = path.copy()
        path[:, :, 5:] = path[:, ::-1, 5:].copy()
    sign = (2 * (z["j"] < 5) - 1)[:, None]
    held = z["kit"][:, :, 0] > 0
    if mode == "wrong":
        ix = rotate(z["live"])
        u = np.arange(len(f))[:, None]
        held = held[u, ix] & z["live"]
        f = f[u, ix]
    carrier = rem * held[:, None]
    known = carrier.sum(2)
    close = np.exp(-path / 700)
    mass = rem * f[:, None]
    t = mass[:, :, :5] @ close[:, :, :5].transpose(0, 2, 1)
    ct = mass[:, :, 5:] @ close[:, :, 5:].transpose(0, 2, 1)
    c = carrier @ close.transpose(0, 2, 1)
    approach = t + 2 * c
    odds = expit(2 * (approach[:, :, 0] - approach[:, :, 1]))

    def mean(a):
        return odds * a[:, :, 0] + (1 - odds) * a[:, :, 1]

    adv = t - ct
    top = mean(adv)
    sec = np.maximum(115 - z["frame"].seconds.to_numpy(), 0)
    late = np.exp(-sec / 24)[:, None]
    deny = expit((3.2 + np.minimum(path[:, 0], path[:, 1]) / 220 - sec[:, None]) / 1.8)
    delay = (carrier * deny[:, None]).sum(2)
    return np.stack(
        [
            sign * top,
            sign * top * late,
            sign * mean(c),
            sign * mean(c * adv),
            sign * adv.max(2),
            sign * known,
            sign * known * late,
            sign * delay,
        ],
        2,
    )


def forecasts(z, budget, truth, basic, extra, w, cv, targets, blend):
    n = len(w)
    rows = np.arange(n)
    out = {t: {m: np.zeros(n) for m in extra} for t in targets}
    fixed = basic[rows, truth]
    observed = {k: f[rows, truth] for k, f in extra.items()}
    for a, b in zip(*cv, strict=True):
        u = budget[a]
        h = np.c_[np.ones(n), ((budget - u.mean(0)) / u.std(0).clip(0.025)).clip(-5, 5)]
        x = h[a]
        val = h[b]
        state = fixed[a]
        table = basic[b]
        for k, f in observed.items():
            q = f[a]
            mu = q.mean(0)
            scale = q.std(0).clip(0.025)
            tr = np.c_[x, state, 0.50 * ((q - mu) / scale).clip(-5, 5)]
            test = np.concatenate([table, 0.50 * ((extra[k][b] - mu) / scale).clip(-5, 5)], axis=2)
            for t, y in targets.items():
                coef = logistic(tr, y[a], penalty=100)
                odds = expit((val @ coef[: x.shape[1]])[:, None] + test @ coef[x.shape[1] :])
                out[t][k][b] = (odds * w[b]).sum(1)
                if blend is not None and k in ["compact", "forward", "material"]:
                    out[t].setdefault("blend_" + k, np.zeros(n))[b] = (odds * blend[b]).sum(1)
                if k == "present":
                    raw = np.c_[x, tr[:, x.shape[1] + basic.shape[2] :]]
                    co = logistic(raw, y[a], penalty=100)
                    prefix = np.c_[val, test[:, 0, basic.shape[2] :]]
                    out[t].setdefault("direct", np.zeros(n))[b] = expit(prefix @ co)
    ct = z["j"] >= 5
    for pred in out["plant"].values():
        pred[ct] = 1 - pred[ct]
    return out


def assess(rows, z, tag, y, bank, split):
    for v in bank.values():
        assert ((v > 0) & (v < 1)).all()
    rr = z["r"]
    n = len(rr)
    ix = np.lexsort((z["j"], z["tick"], rr))
    first = np.zeros(n, bool)
    first[ix[np.unique(rr[ix], return_index=True)[1]]] = True
    assert first.sum() == 1716
    contrasts = [
        ("compact", "forward"),
        ("compact", "material"),
        ("material", "static"),
        ("static", "forward"),
        ("material", "forward"),
        ("wrong", "forward"),
        ("mirror", "forward"),
        ("back", "forward"),
        ("present", "forward"),
        ("shift", "forward"),
        ("fixed", "material"),
        ("compact", "fixed"),
        ("direct", "forward"),
        ("compact", "blend_forward"),
        ("blend_compact", "blend_material"),
        ("blend_compact", "blend_forward"),
        ("forward", "blend_forward"),
    ]
    contrast = [(a, b) for a, b in contrasts if a in bank and b in bank]
    error = {k: (v - y) ** 2 for k, v in bank.items()}
    dif = np.stack([error[a] - error[b] for a, b in contrast], 1)
    for scope, weight in [("all", np.ones(n)), ("first", first), ("later", ~first), ("round", 1 / np.bincount(rr)[rr])]:
        wt = weight / weight.sum()
        stats = intervals(z["frame"], wt, dif)
        for i, (a, b) in enumerate(contrast):
            row = dict(
                split=split,
                scope=scope,
                target=tag,
                model=b,
                reference=a,
                n=(weight > 0).sum(),
                score=wt @ error[b],
                base=wt @ error[a],
                gain=wt @ dif[:, i],
                estimate=wt @ bank[b],
                observed=wt @ y,
                **{k: v[i] for k, v in stats.items()},
            )
            rows.append(row)
            if scope == "all" or (scope == "first" and a == "compact" and b == "forward"):
                print(
                    split,
                    scope,
                    tag,
                    b,
                    a,
                    *[round(row[k], 6) for k in ("score", "base", "gain", "series_low", "series_high")],
                    flush=True,
                )


def alerts(rows, z, out, plant, dist):
    r = z["r"]
    lag = (z["plant"] - z["tick"] - 16) / 64
    assert np.array_equal(plant, lag <= 20)
    order = np.lexsort((z["j"], z["tick"], r))

    def slot(who):
        return ("T" if who < 5 else "CT") + str(who % 5 + 1)

    for model in ["compact", "direct", "static", "forward"]:
        p = out["plant"][model]
        for cut in [0.50, 0.65]:
            offers = order[p[order] >= cut]
            if not len(offers):
                continue
            ix = offers[np.unique(r[offers], return_index=True)[1]]
            success = plant[ix]
            lead = lag[ix[success]]
            rows.append(
                dict(
                    split="strict",
                    scope="alert",
                    target="plant",
                    model=model,
                    n=len(ix),
                    estimate=p[ix].mean(),
                    observed=success.mean(),
                    cut=cut,
                    hits=success.sum(),
                    miss=(~success).sum(),
                    coverage=len(ix) / len(np.unique(r)),
                    early=(lead >= 5).sum(),
                    median=np.median(lead) if len(lead) else None,
                )
            )
            if model != "forward" or cut != 0.65:
                continue
            for ok in [True, False]:
                ex = ix[success == ok]
                for i in ex[np.argsort(out["plant"]["compact"][ex] - p[ex])[:3]]:
                    rec = z["frame"].iloc[i]
                    k = (z["kit"][i, :, 0] > 0) & z["live"][i]
                    print(
                        "case",
                        ok,
                        rec.pair,
                        rec["map"],
                        rec["round"],
                        z["tick"][i] + 16,
                        slot(z["i"][i]),
                        slot(z["j"][i]),
                        slot(k.argmax()) if k.any() else "-",
                        dist[i, 1, :, k].round(0),
                        round(out["plant"]["compact"][i], 3),
                        round(p[i], 3),
                        round(lag[i], 3),
                        "T won",
                        z["win"][i] == (z["j"][i] < 5),
                        flush=True,
                    )


def main():
    d, z, args = data()
    print("updates", len(z["r"]), flush=True)
    feat = blocks(z)
    truth, remain, basic, valid = branches(z)
    dist = grid(z)
    material, f = force(z, remain)
    extra = dict(compact=material[:, :, :0], material=material)
    for k in ["static", "forward", "back", "wrong", "mirror", "shift"]:
        extra[k] = np.concatenate([material, pressure(z, remain, f, dist, k)], axis=2)
    extra["fixed"] = np.broadcast_to(material[:, :1], material.shape)
    extra["present"] = np.broadcast_to(extra["forward"][:, :1], extra["forward"].shape)
    targets = {"win": z["win"], "plant": z["plant"] - z["tick"] - 16 <= 20 * 64}
    print("plants", targets["plant"].sum(), flush=True)
    rows = []
    for split, cv in groups(d, z):
        _, law, _ = fit(z, *args, cv)
        w, rest = likelihood(z, feat, cv, law["full"])
        assert not w[~valid].any()
        print(split, "law", flush=True)
        blend = None
        if split == "strict":
            with np.load(OUT / "scoroditelean-replay-local.npz") as archive:
                ix = archive["age"] == 16
                for key in ["r", "tick"]:
                    np.testing.assert_array_equal(archive[key][ix], z[key])
                gpu = archive["strict_long"][ix, :4].astype(float)
                pair = 0.5 * (law["full"] + gpu / gpu.sum(1, keepdims=True))
                blend = pair[:, CASES % 4] * rest[:, CASES // 4]
                np.testing.assert_allclose(blend.sum(1), 1)
                assert not blend[~valid].any()
        forms = extra if split == "strict" else {k: extra[k] for k in ["compact", "material", "static", "forward"]}
        goal = targets | {"plant": targets["plant"] ^ (z["j"] >= 5)}
        out = forecasts(z, feat[0], truth, basic, forms, w, cv, goal, blend)
        if split == "strict":
            alerts(rows, z, out, targets["plant"], dist)
            np.testing.assert_allclose(np.mean((out["win"]["blend_compact"] - z["win"]) ** 2), 0.147923295, atol=1e-9)
            np.testing.assert_allclose(np.mean((out["win"]["compact"] - z["win"]) ** 2), 0.1481215093, atol=1e-9)
        for t, y in targets.items():
            assess(rows, z, t, y, out[t], split)
    pd.DataFrame(rows).to_csv(OUT / "hemimorphitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

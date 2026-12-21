"""Score pair and winner separately and marginalize them at all pauses.

Only conditional diagnostics use actual pairs, time bins or the presence
of a unique opening kill. Unconditional scores allow no unique opening
as a separate class. Use triggerjoint's held hazard in four time bins
for the prospective forecasts. For round prediction rescale the same
conditional probabilities to focalprice's incidence and keep the prior
payoff and the continuous site weight from isleearly. Both200 repeats
the previous islemix result exactly. Shot and damage targets on the
event pair exclude ambiguous direction from diagnostic scoring.

Each pause gets equal mass except for round prediction, which gives
equal weight per series, round within series and pause within round.
Series intervals keep predictions fixed. Development comparisons only.
"""

import argparse

import numpy as np
import pandas as pd
from edgejoint16 import combine, reduce
from focalprice16 import forecast, parts, readout
from history16 import OUT, development
from isleearly16 import fixed
from isleearly16 import path as prior
from islegrid16 import FILE, SPLITS
from islescore16 import total
from islestretch16 import path as stretch
from jettynet16 import CHECKS, STEPS, path
from order16 import weights
from reticleevent16 import data
from scipy.special import expit, logit
from tidetail16 import intervals
from triggergrid16 import EDGES

REV = np.arange(25).reshape(5, 5).T.ravel()


def archive(split):
    return OUT / f"jettyscore-{split}-local.npz"


def baseline(split):
    v = readout(split)
    r = v["r"]
    with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        h = f["time"].astype(float)
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        strength = fixed(f["distance"], f["rate"], f["progress"], f["team"])["strong"]
        base = f["base"]
    with np.load(OUT / f"islevalue-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        direct = f["direct"]

    def win(p):
        value = forecast(p, v["values"]).clip(1e-8, 1 - 1e-8)
        return expit(base + strength * (logit(value) - logit(direct.clip(1e-8, 1 - 1e-8))))

    rate = 1 - v["pressure"][:, 50]
    with np.load(stretch(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        _, p, q = parts(total(f["q200"][:, 0].astype(float).sum(1)))
        both = combine(rate, p, q)
    with np.load(OUT / f"isleearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(f["strong"], win(v["pressure"]), atol=1e-7)
    return r, h, rate, win, both


def factors(h):
    first = h[:, :, :25]
    second = h[:, :, 25:][:, :, REV]
    denom = first + second
    mass = denom.sum(2, keepdims=True)
    return mass, denom / mass, first / denom.clip(min=1e-60)


def join(mass, pair, who):
    offered = mass * pair
    return np.concatenate([offered * who, (offered * (1 - who))[:, :, REV]], 2)


def get(split, key, r):
    with np.load(path(split, key)) as f:
        np.testing.assert_array_equal(f["r"], r)
        return {step: f["p" + str(step)].astype(float) for step in STEPS}


def models(split, r, h):
    mass, px, dx = factors(h)
    np.testing.assert_allclose(join(mass, px, dx), h)
    yield "trigger", px, dx
    joint = get(split, "joint", r)
    rank = get(split, "rank", r)
    duel = get(split, "duel", r)
    for t in STEPS:
        p, q = joint[t][..., 0], joint[t][..., 1]
        a, b = rank[t][..., 0], duel[t][..., 1]
        yield "joint" + str(t), p, q
        yield "separate" + str(t), a, b
        yield "rank" + str(t), a, dx
        yield "duel" + str(t), px, b
    yield "shot", p, joint[220][..., 2]
    yield "damage", p, joint[220][..., 3]
    yield "chain", p, joint[220][..., 4]
    yield "pair", p, dx
    yield "winner", px, q
    yield "blend", 0.5 * (p + a), 0.5 * (q + b)
    yield "smooth", 0.5 * (p + px), 0.5 * (q + dx)
    yield "hybrid", a, q
    yield "early_duel", a, duel[40][..., 1]
    yield "early_joint", p, joint[40][..., 1]
    yield "equal", p, np.full_like(q, 0.5)
    yield "reverse", p, 1 - q
    if split == "strict":
        for key in CHECKS:
            mat = get(split, key, r)[220]
            yield key, mat[..., 0], mat[..., 1]


def build(split):
    r, h, rate, win, both = baseline(split)
    with np.load(FILE) as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ix], r)
        valid = f["valid"][ix, :25]
        event = f["pos"][ix, 0]
        delay = f["delay"][ix, 0]
    t = data()
    ok = event < 50
    idx = np.flatnonzero(ok)
    bin = np.searchsorted(EDGES, delay[idx], side="right")
    named = t["pair"][ix[idx]]
    target = np.zeros_like(h)
    target[idx, bin, event[idx]] = 1
    mass = h.sum(2, keepdims=True)
    truth = total(target.sum(1))
    step = total(target)
    records = {}

    def put(task, key, v):
        records[task + "_" + key] = v

    def loss(task, key, p, y):
        put(task, key, np.square(p - y).reshape(len(y), -1).sum(1))

    out = dict(r=r, ok=ok, early=delay < 64)
    out["win_both200"] = win(both)
    out["law_both200"] = both
    for key, pair, who in models(split, r, h):
        assert np.isfinite(pair).all() and not (pair * ~valid[:, None]).any()
        np.testing.assert_allclose(pair.sum(2), 1, atol=2e-6)
        pair = pair / pair.sum(2, keepdims=True)
        assert who.min() >= 0 and who.max() <= 1
        chance = join(mass, pair, who)
        np.testing.assert_allclose(chance.sum(2, keepdims=True), mass, atol=1e-8)
        law = total(chance.sum(1))
        loss("time", key, total(chance), step)
        for task in ("edge", "pair", "shooter", "victim", "side"):
            loss(task, key, reduce(law, task), reduce(truth, task))
        loss("rank", key, pair[idx, bin], np.eye(25)[named])
        direct = who[idx, bin, named]
        for task in ("kill", "fire", "hit"):
            value = t[task][ix[idx]]
            loss(task, key, direct[value != 0.5], value[value != 0.5])
        adjusted = total(law[:, :50] * rate[:, None] / (1 - law[:, 50:]))
        out["win_" + key] = win(adjusted)
        if key in (
            "trigger",
            "joint220",
            "separate220",
            "rank220",
            "duel220",
            "chain",
            "smooth",
            "hybrid",
            "early_joint",
            "early_duel",
            "joint40",
        ):
            out["law_" + key] = adjusted
        if key in ("joint220", "trigger", "chain", "separate220"):
            out["diagnostic_" + key] = direct
        print(split, key, flush=True)
    for task in ("kill", "fire", "hit"):
        out["ids_" + task] = idx[t[task][ix[idx]] != 0.5]
    np.savez(archive(split), **out, **records)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(archive(split)) as f:
            r, ok, early = f["r"], f["ok"], f["early"]
            for task in ("rank", "kill", "hit", "fire", "time", "edge", "pair", "victim", "shooter", "side", "win"):
                ids = (
                    f["ids_" + task]
                    if task in ("kill", "fire", "hit")
                    else np.flatnonzero(ok)
                    if task == "rank"
                    else np.arange(len(r))
                )
                y = d.win.to_numpy()[r]
                err = {
                    k[len(task) + 1 :]: ((f[k] - y) ** 2 if task == "win" else f[k])
                    for k in f
                    if k.startswith(task + "_")
                }
                ref = "trigger" if task != "win" else "both200"
                pairs = [(ref, key) for key in err if key != ref]
                pairs += [
                    (key, "joint220") for key in ["separate220", "chain", "equal", "reverse", *CHECKS] if key in err
                ]
                if task == "hit":
                    pairs.extend([("joint220", "damage")])
                if task == "fire":
                    pairs.extend([("joint220", "shot")])
                parts = {"all": np.ones(len(ids), bool)}
                if split == "strict" and task in ("rank", "kill", "fire", "hit"):
                    parts.update(early=early[ids], late=~early[ids])
                for scope, keep in parts.items():
                    select = pairs
                    if scope != "all" or task in ("shooter", "victim", "side", "pair", "fire", "hit"):
                        select = [
                            (a, b)
                            for a, b in pairs
                            if b
                            in (
                                "separate220",
                                "joint220",
                                "shot",
                                "damage",
                                "chain",
                                "hybrid",
                                "early_duel",
                                "early_joint",
                                "smooth",
                            )
                        ]
                    frame = d.iloc[r[ids[keep]]]
                    w = weights(frame) if task == "win" else np.full(len(frame), 1 / len(frame))
                    diff = np.stack([err[a][keep] - err[b][keep] for a, b in select], 1)
                    ci = intervals(frame, w, diff)
                    for j, (a, b) in enumerate(select):
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=task,
                                ref=a,
                                model=b,
                                n=len(frame),
                                base=w @ err[a][keep],
                                score=w @ err[b][keep],
                                gain=w @ diff[:, j],
                                **{k: v[j] for k, v in ci.items()},
                            )
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "jettyscore.csv", index=False, float_format="%.10f")
    print(
        frame.query(
            "split=='strict' and scope=='all' and ref in ('trigger','both200') and task in ('rank','kill','time','win')"
        )
        .iloc[:, :13]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        for split in [args.split] if args.split else SPLITS:
            build(split)
    if not args.split:
        score()

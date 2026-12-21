"""Score site occupancy, gunfight, rotation, round resolution and winner.

Score the direct head of a pure model, both heads of the multitask
model and fixed transfers to the prior Marsh ensemble. Compare with a
North timing update using the older within-window participants and
Larch reply distribution. Quiettime omits North's additional histories
and cue blocks. Shift adds half the log probability difference from
the two heads fitted together. Mix averages the forecasts. These are
exploratory comparisons on overlapping development panels. Intervals
resample series with forecasts held fixed. Positive gains favor model.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import COL, LINK, WIN
from larchnet16 import path as response
from marshmix16 import norm
from northnet16 import path as opening
from northprior16 import forecast
from northprior16 import path as prior
from oakgrid16 import FIGHT
from oaknet16 import MAIN, SPLITS, TEST, path, read
from order16 import weights
from tidetail16 import intervals


def local(split):
    return OUT / f"oakscore-{split}-local.npz"


def first(split, r):
    with np.load(response(split, "linked")) as f:
        np.testing.assert_array_equal(f["r"], r)
        reply = f["cond"].astype(float)
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        base = f["edge_blend"]
        out = {"marsh": f["blend"]}
    for key, model in [("joint", "north"), ("quiet", "quiettime")]:
        with np.load(opening(split, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            time = f["p260"].astype(float).reshape(len(r), 2, -1).sum(2, keepdims=True)
        out[model] = forecast(0.5 * (base + norm(base, 2) * time), reply)
    return out


def change(p, a, b):
    return norm(p * np.sqrt(((a + 1.0e-4) / (b + 1.0e-4)).clip(0.15, 6)), 1)


def build(split):
    z = read()
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    live = z["live"][use]
    aux = z["aux"][use]
    known = z["known"][use]
    target = z["target"][use]
    truth = np.eye(6)[target]
    q = np.eye(5)[z["fight"][use]]
    site = np.eye(7)[z["site"][use]]
    future = np.eye(29)[z["code"][use]]
    out = dict(r=r, known=known)

    def score(task, name, value):
        assert np.isfinite(value).all() and value.shape == (len(r),)
        out[task + "__" + name] = value

    def loss(v, w):
        return np.square(v - w).sum(1)

    def assess(name, p):
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
        assert p.min() >= -1e-6
        score("resolution", name, loss(p @ LINK, truth @ LINK))
        score("plant", name, ((p - truth) @ LINK[:, 1]) ** 2)
        score("win", name, ((p - truth) @ WIN) ** 2)
        score("joint", name, loss(p, truth))

    north = first(split, r)
    for key, v in north.items():
        score("sequence", key, loss(v, future))
        score("fight", key, loss(v @ np.eye(5)[FIGHT], q))
    for policy in ("review", "clock"):
        with np.load(OUT / f"marshearly-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            p = f["combo"].astype(float)
        assess("marsh_" + policy, p)
    for key in MAIN + (TEST if split == "strict" else ()):
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            if key == "pure":
                assess("pure", f["direct"].astype(float))
                continue
            px = f["cross"].astype(float)
            chain = f["chain"].sum(1).astype(float)
            actor = f["actor"].astype(float)
            value = f["byfight"].astype(float)
            direct = f["direct"].astype(float)
        score("fight", key, loss(px.sum(2), q))
        score("pressure", key, loss(px.sum(1), site))
        score("cross", key, loss(px.reshape(len(r), -1), (q[:, :, None] * site[:, None, :]).reshape(len(r), -1)))
        for side, mask in (("ct", np.arange(10) >= 5), ("t", np.arange(10) < 5)):
            eligible = live & mask & (z["near"][use] > 650)
            out[side] = eligible.any(1)
            score(side, key, (((actor[:, :, 0] - aux[:, :, 0]) ** 2) * eligible).sum(1) / eligible.sum(1).clip(min=1))
        for j, task in enumerate(["close", "death", "opener", "traded"]):
            score(task, key, ((actor[:, :, j] - aux[:, :, j]) ** 2).sum(1) / live.sum(1))
        assess(key, chain)
        assess("direct_" + key, direct)
        if key not in ("joint", "round"):
            continue
        for policy in ("review", "clock"):
            if (policy == "review") != (key == "round"):
                continue
            with np.load(OUT / f"marshearly-{split}-{policy}-local.npz") as f:
                p = f["combo"].astype(float)
            fixed = (north["north"] @ np.eye(5)[FIGHT])[:, :, None]
            plug = (fixed * value).sum(1)
            u = change(p, chain, direct)
            project = p * ((u @ LINK) / (p @ LINK).clip(min=1e-10))[:, COL]
            trials = dict(
                mix=(p + chain) * 0.5,
                quarter=0.75 * p + 0.25 * chain,
                shift=u,
                flow=project,
                mixdirect=(p + direct) * 0.5,
                plug=plug,
                plugshift=change(p, plug, chain),
            )
            for name, candidate in trials.items():
                assess(name + "_" + policy, candidate)
    np.savez(local(split), **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(local(split)) as f:
            z = dict(f)
        df = d.iloc[z["r"]].reset_index(drop=True)
        tasks = sorted({k.split("__")[0] for k in z if "__" in k})
        for task in tasks:
            bank = {k.split("__")[1]: v for k, v in z.items() if k.startswith(task + "__")}
            use = z["known"].copy() if task in ("cross", "pressure", "ct", "t", "close") else np.ones(len(df), bool)
            if task in ("ct", "t"):
                use &= z[task]
            for policy in ("review", "clock"):
                pairs = [(k, "joint") for k in ("round", *TEST) if k in bank and "joint" in bank]
                if task in ("fight", "sequence"):
                    pairs.extend([("marsh", "north"), ("north", "quiettime")])
                if task == "fight":
                    pairs.append(("joint", "north"))
                if task in ("resolution", "plant", "win", "joint"):
                    key = "round" if policy == "review" else "joint"
                    base = "marsh_" + policy
                    pairs.extend(
                        [
                            ("pure", "direct_joint"),
                            ("pure", "joint"),
                            ("direct_joint", "joint"),
                            ("direct_round", "round"),
                            (base, key),
                            (base, "pure"),
                            (key, "plug_" + policy),
                            ("mixdirect_" + policy, "mix_" + policy),
                        ]
                    )
                    pairs.extend(
                        (base, k + "_" + policy) for k in ("mix", "mixdirect", "quarter", "flow", "shift", "plugshift")
                    )
                frame = df[use]
                w = weights(frame) if policy == "review" else np.ones(len(frame)) / len(frame)
                diff = np.stack([(bank[a] - bank[b])[use] for a, b in pairs], 1)
                ci = intervals(frame, w, diff)
                for j, (a, b) in enumerate(pairs):
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            task=task,
                            ref=a,
                            model=b,
                            n=len(frame),
                            base=w @ bank[a][use],
                            score=w @ bank[b][use],
                            gain=w @ diff[:, j],
                            **{k: v[j] for k, v in ci.items()},
                        )
                    )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "oakscore.csv", index=False, float_format="%.10f")
    print(
        t.query(
            "split=='strict' and policy=='review' and task in ['pressure','win','resolution','sequence'] "
            "and ref in ['north','direct_joint','pure','marsh_review','wrong','quiet']"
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
    if args.split:
        build(args.split)
    else:
        if not args.score:
            for split in SPLITS:
                build(split)
        score()

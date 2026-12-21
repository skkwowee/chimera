"""Which side wins an opening fight? Isolate the two players' facing angles.

Condition on each possible first opposing firearm kill pair. Train with
unique killers in the training fold. Test clocks never receive first-pair
identity. Hold current loadout, movement, body position and static ray
geometry fixed while replacing both players' yaw and pitch with earlier
or living teammates' values. Test smoke, flash and cue controls separately.
Cues use demo estimates, including in-radius steps. No receipt is known.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from competition16 import degrees
from edgepick16 import sides
from firstrike16 import I, J
from focalprice16 import forecast, parts, readout
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from order16 import weights
from reticledir16 import joint
from reticleevent16 import data
from scipy.special import expit
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read


def path(split):
    return OUT / f"focalangle-{split}-local.npz"


def features(h, r):
    now = h[r, -1]
    n = len(r)
    live = now[:, :, 5] > 0
    peer = rotate(live)
    q = np.arange(n)[:, None]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        state = f["state"]
        cue = f["cue"]
        motion = f["forward"]
        valid = f["valid"]
    with np.load(OUT / "reticleboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        gear = f["base"][:, :, 33:43]
        delay = f["delay"]
    with np.load(OUT / "pastview-local.npz") as f:
        blind = f["flash"][r, -1] > 0
        smoke = f["smoke"][r, -1][:, I, J]
        seen = f["possible"][r, -1][:, I, J]
    info = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    load = (info[:, :, 0] >= 4) & (info[:, :, 1] > 0) & (info[:, :, 2] == 0) & live
    np.testing.assert_array_equal((load & ~blind)[:, I] & valid, state[:, :, 16] > 0)
    ready = load[:, I]
    clock = ready * np.exp(-np.nan_to_num(delay[:, I]).clip(0, 128) / 16)
    ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -2:][:, :, I, J]
    wall = ray[:, -1].any(2) & valid
    fraction = ray[:, -1].mean(2)
    old = ray[:, 0].any(2) & valid

    def stack(*xs):
        v = np.stack(np.broadcast_arrays(*xs), axis=2).astype("f")
        a, b = sides(v * valid[:, :, None])
        return a - b

    def join(*xs):
        return np.concatenate(xs, axis=2)

    health = state[:, :, 18]
    speed = state[:, :, 22]
    fast = motion[:, :, 5]
    moving = motion[:, :, 0]
    near = state[:, :, 0]
    economy = join(stack(I < 5, health, state[:, :, 20], health * near, ready, clock), gear)
    movement = stack(
        speed, fast, moving, fraction, wall, old, wall & ~old, near * speed, speed * ready, speed * wall, clock * wall
    )

    def orient(t, utility=True):
        x = now.copy()
        if t == "peer":
            x[:, :, 3:5] = now[q, peer, 3:5]
        elif t:
            x[:, :, 3:5] = h[r, -1 - t, :, 3:5]
        ang = degrees(x)[:, I, J]
        aim = np.exp(-ang / 18)
        fine = np.exp(-ang / 4)
        clear = wall
        if utility:
            clear = clear & ~smoke & ~blind[:, I]
        return stack(
            aim,
            fine,
            aim * near,
            aim * ready,
            aim * clock,
            fine * clock,
            aim * fast,
            aim * moving,
            aim * clear,
            fine * clear,
            aim * clock * clear,
            fine * clock * clear,
            clear * (ang < 35),
            clear * (ang < 10),
            fine * speed,
            aim * clear * fraction,
            aim * (~old) * clear,
            aim * clear * (1 - state[:, :, 19]),
        )

    hit = stack(*(cue[:, :, k] for k in [0, 2, 4, 6, 8, 10, 11]))
    impair = stack(blind[:, I], clock * blind[:, I], smoke * clock, seen, seen * clock, seen * speed)
    core = join(economy, movement)
    pose = orient(0)
    return dict(
        material=economy,
        move=core,
        now=join(core, pose),
        dry=join(core, orient(0, False)),
        prior=join(core, orient(1)),
        peer=join(core, orient("peer")),
        cues=join(core, pose, impair, hit),
    )


def build(split):
    d, h, _, _ = development()
    t = data()
    r = t["r"]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    x = features(h, r)
    rows = np.flatnonzero(t["known"])
    label = t["kill"][rows]
    out = {}
    for key, mat in x.items():
        train = mat[rows, t["pair"][rows]].astype(float)
        v = np.zeros((len(r), 25))
        for a, b in groups:
            j = a[rows]
            model = fitlog(train[j], label[j], 0.15)
            v[b] = expit(mat[b] @ model.coef_[0] + model.intercept_[0])
        out[key] = v[use]
        print(split, key, flush=True)
    np.savez(path(split), r=r[use], **out)


def predictions(split):
    z = readout(split)
    with np.load(path(split)) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        models = {k: f[k] for k in f.files if k != "r"}
    models["support"] = parts(z["pressure"])[2]
    models["even"] = np.full_like(models["now"], 0.5)
    return z, models


def score():
    d = development()[0]
    t = data()
    obs = read()
    rows = []
    for split in SPLITS:
        z, models = predictions(split)
        r = z["r"]
        ix = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][ix], r)
        valid = t["known"][ix]
        win = d.win.to_numpy()[r]
        edge = np.c_[obs["edge"][ix], obs["k"][ix] < 0]
        ray = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1][:, I, J].any(2)
        opened = ray.any(1)
        errors = {}
        for name, v in models.items():
            p = joint(z["pressure"], v)
            a = v[np.arange(len(r)), t["pair"][ix]]
            errors[name] = dict(
                direction=(a - t["kill"][ix]) ** 2,
                win=(forecast(p, z["values"]) - win) ** 2,
                edge=((p - edge) ** 2).sum(1),
            )
        for task in ["direction", "win", "edge"]:
            for ref, key in [
                ("material", "move"),
                ("move", "now"),
                ("prior", "now"),
                ("peer", "now"),
                ("dry", "now"),
                ("now", "cues"),
                ("cues", "support"),
                ("move", "support"),
                ("even", "support"),
            ]:
                for scope, sel in dict(all=ix >= 0, ray=opened, hidden=~opened).items():
                    if split != "strict" and scope == "hidden":
                        continue
                    m = valid & sel if task == "direction" else sel
                    frame = d.iloc[r[m]]
                    w = weights(frame) if task == "win" else np.ones(m.sum()) / m.sum()
                    a = errors[ref][task][m]
                    b = errors[key][task][m]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=ref,
                            model=key,
                            n=m.sum(),
                            base=w @ a,
                            score=w @ b,
                            gain=w @ (a - b),
                            **compare(frame, a - b, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "focalangle.csv", index=False)
    print(
        df.query("split=='strict' and scope=='ray' and task in ['win','direction']")[
            ["task", "ref", "model", "n", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()

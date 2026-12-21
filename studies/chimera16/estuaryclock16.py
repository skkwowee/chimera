"""Transfer tactical features to all regular preplant development clocks.

No designated duel. Active uses players who dealt or took recent gun
damage or fired in the last half second. Split separates their pool from
other living players. Angle controls cycle teammates' aim. Reverse flips
velocity on projected visibility. Reload and weapon timers come from
current telemetry. Never fit to held forecasts. Compare both a direct
roster and site design and an additive shift to a previously held
five-second and fifteen-second branch model. Intervals resample series
at fixed predictions. Equal series then rounds then clocks.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from costhurt16 import family
from deltarisk16 import SPLITS, design
from estuarygrid16 import read
from estuaryvalue16 import pooled, updates
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept
from leanclock16 import weights
from passagegrid16 import read as grid
from scipy.special import expit, logit
from volleyfirst16 import folds


def gear(z):
    r = z["row"]
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        x = f["x"][:, -1]
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        held = family(f["held"])
    a = z["x"][:, -1]
    loaded = (held > 0) & (a[:, :, 8] > 0) & (a[:, :, 9] == 0)
    primary = x[:, :, 3] / 2 - 64 * x[:, :, 0]
    switch = (x[:, :, 4] - x[:, :, 0]) * 64
    wait = np.maximum(np.nan_to_num(primary), np.nan_to_num(switch)).clip(0, 128)
    p = z["line"][:, :2].max((1, 3))
    now = z["wall"][:, 1].any(2)
    g = np.stack([*(held == i for i in range(1, 9)), loaded], axis=-1).astype(float)
    w = np.stack(
        [
            wait * loaded,
            (wait > 8) & loaded,
            (wait > 32) & loaded,
            wait * loaded * p,
            wait * loaded * now,
            np.nan_to_num(x[:, :, 1]).clip(0, 10),
        ],
        axis=-1,
    )
    # Reassign the clock before multiplying by local exposure.
    # Rotating the final product would preserve a pooled team sum.
    peer = rotate(z["live"])
    swapped = np.take_along_axis(w, peer[:, :, None], axis=1)
    swapped[:, :, 3] = swapped[:, :, 0] * p
    swapped[:, :, 4] = swapped[:, :, 0] * now
    return g, w, swapped


def features(z):
    live = z["live"]
    n = len(live)
    # No injury pair at this landmark. Remove columns referencing
    # either endpoint from the actor state before any fitting.
    z.update(i=np.full(n, -1), j=np.full(n, -1), ours=np.zeros_like(live))
    v, _ = design(z)
    v["base"] = np.delete(v["base"], [0, 1, 2, 20, 21, 24, 25, 26, 27, 28], axis=1)
    g, w, decoy = gear(z)
    v["gun"] = g[live]
    v["wait"] = w[live]
    v["peer"] = decoy[live]
    damp = z["damage"][:, 1]
    active = (z["emit"][:, 1, :, 0] > 0) | damp.any(1) | damp.any(2)
    pose = ["pose", "advance"]
    groups = pose + ["action", "cover", "reaction"]
    pool = pooled(v, live)
    del pool["dry"]
    assert not np.allclose(pool["peer"], pool["wait"])
    focus = pooled({k: v[k] for k in pose}, live, active)
    pool["active"] = np.c_[focus["pose"], focus["advance"]]
    pool["quiet"] = np.c_[pool["pose"], pool["advance"]] - pool["active"]
    cases = dict(
        core=[],
        vital=["base"],
        angle=pose,
        reverse=["pose", "reverse"],
        wrong=["rotate", "turned"],
        all=groups,
        shuffle=groups[:-1] + ["shuffle"],
        split=["active", "quiet", "action", "cover", "reaction"],
        gun=groups + ["gun"],
        wait=groups + ["gun", "wait"],
        peer=groups + ["gun", "peer"],
        full=["base", *groups, "gun", "wait"],
    )
    return pool, cases, active.any(1)


def path(split):
    return OUT / f"estuaryclock-{split}-local.npz"


def build(split):
    d = development()[0]
    z = read()
    r = z["row"]
    g = grid()
    np.testing.assert_array_equal(g["r"], r)
    pool, cases, active = features(z)
    y = d.win.to_numpy(float)[r]
    x = intercept(np.asarray(g["base"], float) * np.sqrt(140 * 0.04))
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    pred = {k: np.full(len(y), np.nan) for k in cases}
    for step, (a, b) in enumerate(groups):
        beta = fit(x[a], y[a], 140)
        held = updates(x, beta, np.zeros(len(y)), y, a, b, pool, cases)
        for k, p in held.items():
            assert np.isnan(pred[k][b]).all()
            pred[k][b] = p
        if step % 20 == 0:
            print(split, step, flush=True)
    out = {k: v[use] for k, v in pred.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    with np.load(OUT / f"passagevalue-{split}-local.npz") as f:
        np.testing.assert_array_equal(r[use], f["r"])
        out["passage"] = f["full"]
    for k in ["all", "wait", "split", "full", "gun", "angle"]:
        shift = logit(out[k].clip(1e-7, 1 - 1e-7)) - logit(out["core"].clip(1e-7, 1 - 1e-7))
        out["offset_" + k] = expit(logit(out["passage"].clip(1e-7, 1 - 1e-7)) + shift)
    np.savez(path(split), r=r[use], active=active[use], **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            p = dict(f)
        r = p.pop("r")
        active = p.pop("active")
        y = d.win.to_numpy()[r]
        losses = {k: (y - v) ** 2 for k, v in p.items()}
        for scope, mask in dict(all=r >= 0, active=active, quiet=~active).items():
            if split != "strict" and scope != "all":
                continue
            frame = d.iloc[r[mask]]
            w = weights(frame)
            pairs = [
                ("core", "angle"),
                ("reverse", "angle"),
                ("wrong", "angle"),
                ("core", "all"),
                ("angle", "all"),
                ("shuffle", "all"),
                ("all", "split"),
                ("all", "gun"),
                ("gun", "wait"),
                ("peer", "wait"),
                ("vital", "full"),
                ("core", "full"),
                ("passage", "core"),
                ("passage", "full"),
            ]
            pairs.extend([("passage", k) for k in p if k.startswith("offset_")])
            for ref, key in pairs:
                diff = (losses[ref] - losses[key])[mask]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=ref,
                        model=key,
                        n=len(frame),
                        base=w @ losses[ref][mask],
                        score=w @ losses[key][mask],
                        gain=w @ diff,
                        **compare(frame, diff, w),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "estuaryclock.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            (tab.scope == "all") & (tab.split == "strict"),
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        for s in [args.split] if args.split else SPLITS:
            build(s)
    if not args.split:
        score()

"""Held development evaluation of site control, trades and players.

All stages predict from the original pause. Score the eight actor
tasks as sums of binary Brier losses divided by current roster size.
Site resolution and the five-class actor fate tests omit four unknown
continuing snapshots. Every other endpoint includes them unless part
of an actor comparison. Fight includes all 29 alternatives. The
replacement law holds Umber's other 90% fixed and swaps the final
10% Guard share. Reprice this law with each network's own six-way
outcomes given the fight. Compare terminal-only, multitask direct and
integrated estimates. Transfer a quarter of the log probability change
from replacing Guard onto Vale pace_safe. All refits are development.
Paired intervals resample series conditional on fixed models.
"""

import numpy as np
import pandas as pd
import wakenet16 as before
from history16 import OUT, development
from northearly16 import shift
from pinescore16 import loss
from reednet16 import path as guard
from shoalscore16 import checks
from tarnscore16 import score29


def comparisons(mod, strict):
    if mod == before:
        pairs = [("guard", "joint"), ("blank", "joint"), ("guard", "blank")]
        if strict:
            pairs += [(k, "joint") for k in mod.TEST] + [("blank", "angle"), ("blank", "access")]
        return pairs
    pairs = [
        ("joint", "smooth"),
        ("smooth", "fate"),
        ("fate", "readout"),
        ("fate", "open"),
        ("joint", "fate"),
        ("joint", "readout"),
        ("joint", "open"),
    ]
    if strict:
        pairs += [(k, "fate") for k in ("raw", "alternate", "stale", "rotate", "heavy")]
        pairs += [("joint", "raw"), ("detached", "readout"), ("raw", "open")]
    return pairs


def evaluate(z, a, d, s, rows, mod, name):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    frame = d.iloc[r].reset_index(drop=True)
    live = z["live"][use]
    y = a["aux"][use]
    truth = np.eye(6)[z["target"][use]]
    target = np.eye(29)[z["code"][use]]
    site = np.eye(7)[z["site"][use]]
    known = z["known"][use]
    all_ = r >= 0
    control = "guard" if mod == before else "joint"
    arch = mod.MAIN + (mod.TEST if s == "strict" else ())
    with np.load(OUT / f"umbereval-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        law = f["blend"]
    with np.load(guard(s, "guard")) as f:
        np.testing.assert_array_equal(r, f["r"])
        fixed = law - 0.1 * f["fight"].astype(float)
    assert fixed.min() > -1e-7
    labels = ("reach", "death", "input", "release", "outgoing", "incoming", "open", "traded")
    personal = {}
    states = {}
    games = {}
    combat = {}
    mixed = {}
    tail = {}
    result = {}
    futures = {}
    transfers = {}
    for key in (control, *arch):
        path = guard(s, "guard") if key == "guard" else before.path(s, "joint") if key == "joint" else mod.path(s, key)
        with np.load(path) as f:
            np.testing.assert_array_equal(r, f["r"])
            plain = f["direct"].astype(float)
            games["head_" + key] = loss(plain, truth)
            if key == "pure":
                games["pure"] = games.pop("head_pure")
                continue
            p = f["actor"].astype(float)
            q = f["fight"].astype(float)
            u = f["site"].astype(float)
            v = f["chain"].astype(float).sum(1)
            prices = f["byfight"].astype(float)
            if "fate" in f:
                t = f["fate"].astype(float)
                np.testing.assert_allclose(t.sum(2), live, atol=1e-6)
                goal = np.eye(5)[a["fate"][use]] * live[:, :, None]
                err = np.square(t - goal).sum(1) / live.sum(1)[:, None]
                futures[key] = dict(actor=err.sum(1), dead=err[:, 0], near=err[:, 3], other=err[:, 4])
        err = np.square(p - y).sum(1) / live.sum(1)[:, None]
        personal[key] = dict(zip(labels, err.T, strict=True))
        delta = u - site
        states[key] = dict(
            site=np.square(delta).sum(1),
            plant5=delta[:, 4] ** 2,
            terminal=delta[:, 5:].sum(1) ** 2,
            carrier=delta[:, 2:4].sum(1) ** 2,
            superior=delta[:, 3] ** 2,
        )
        combat[key] = score29(q, target)
        new = fixed + 0.1 * q
        np.testing.assert_allclose(new.sum(1), 1.0, atol=1e-6)
        np.testing.assert_array_less(-1e-7, new)
        mixed[key] = score29(new, target)
        games[key] = loss(v, truth)
        value = (new[:, :, None] * prices).sum(1)
        np.testing.assert_allclose(value.sum(1), 1.0, atol=1e-6)
        tail[key] = loss(value, truth)
        if key == control or key in mod.MAIN:
            result[key] = new
            transfers[key] = value
    pairs = comparisons(mod, s == "strict")
    for scope, bank, mask in [
        ("personal", personal, known),
        ("site", states, known),
        ("combat", combat, all_),
        ("mixed", mixed, all_),
        ("reprice", tail, all_),
        ("fate", futures, known),
    ]:
        tests = [(k, j) for k, j in pairs if k in bank and j in bank]
        if tests:
            checks(rows, s, frame, scope, bank, tests, mask)
    tests = pairs + [("head_" + k, k) for k in tail]
    if "pure" in games:
        k = "joint" if mod == before else "readout"
        tests.extend([("pure", k), ("pure", "head_" + k)])
    for policy in ("review", "clock"):
        checks(rows, s, frame, "game", games, tests, all_, policy)
        with np.load(OUT / f"valeflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            base = f["pace_safe"]
        adjusted = {k: shift(base, v, transfers[control], 0.25) for k, v in transfers.items()}
        np.testing.assert_allclose(adjusted[control], base, atol=1e-7)
        checks(
            rows,
            s,
            frame,
            "transfer",
            {k: loss(v, truth) for k, v in adjusted.items()},
            [(control, k) for k in adjusted if k != control],
            all_,
            policy,
        )
        np.savez(OUT / f"{name}-{s}-{policy}-local.npz", r=r, **adjusted)
    np.savez(OUT / f"{name}-{s}-local.npz", r=r, **result)


def score(mod, name):
    z, a, b = before.inputs()
    if mod != before:
        a["fate"] = mod.labels(z, b)
    rows = []
    d = development()[0]
    for s in mod.SPLITS:
        evaluate(z, a, d, s, rows, mod, name)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    score(before, "wakescore")

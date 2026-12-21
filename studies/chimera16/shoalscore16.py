"""Separate first-kill timing from formation, target and continuation.

Score forecast probabilities at routine development clocks. One target
is the first unique opposing gun HP exchange within 3s. Another is the
first unique opposing gun kill within 5s. Assess all available actors
and ordered pairs, including the no-unique-event alternative. Compare
time, actor, direction and assignment with fixed inputs. Never restrict
to observed contact except for the separately labeled conditional
diagnostic. Evaluate held distributions only.

Pine retains Marsh within-window assignments and averages incidence in
two windows with North quiet. Interpolate Shoal timing or assignment
separately and score the original 29 states through Larch's conditional
responses and survival. Reed's reference includes 10% Guard. Price all
states with previously fitted North continuation laws and test transfer
to the short-handed forecast. Short reuses Reed's development-selected
slope, keeping validation and independent confirmation closed. All
intervals hold predictions fixed and exclude selection uncertainty.
"""

import argparse

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, I, J
from larchearly16 import LINK, WIN, joint
from larchnet16 import path as reply
from marshmix16 import norm
from northearly16 import COUNTS, integrate, shift
from northearly16 import path as payoff
from northnet16 import path as north
from northprior16 import forecast
from northprior16 import path as prior
from oaknet16 import read
from pinescore16 import compare, loss
from reednet16 import FIGHT, RESPONSE
from reednet16 import path as guard
from shoalnet16 import MAIN, SPLITS, TEST, path
from triggergrid16 import EDGES


def label(slot, when, width):
    a = np.zeros((len(slot), width, 50))
    k = np.flatnonzero(slot < 50)
    a[k, when[k], slot[k]] = 1.0
    return a


def event(p, t):
    v = p - t
    e = v.sum(1)
    out = e.sum(1) ** 2
    split = v.sum(2)

    def score(x):
        return np.square(x).sum(1) + out

    return dict(
        ordered=score(v.reshape(len(v), -1)),
        time=score(split),
        pair=score(e),
        shooter=score(e.reshape(-1, 10, 5).sum(2)),
        victim=score(e @ np.eye(10)[J]),
        incidence=out,
        early=split[:, : split.shape[1] // 2].sum(1) ** 2,
    )


def base(split, r):
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        original = f["edge_blend"]
    with np.load(north(split, "quiet")) as f:
        np.testing.assert_array_equal(r, f["r"])
        quiet = f["p260"].astype(float)
        time = quiet.reshape(len(r), 2, -1).sum(2, keepdims=True)
    return quiet, 0.5 * (original + time * norm(original, 2))


def checks(rows, split, frame, scope, book, tests, mask, policy="review"):
    for task in next(iter(book.values())):
        values = {k: v[task] for k, v in book.items()}
        compare(rows, split, policy, scope, task, frame, values, tests, mask)


def run(z, d, split, rows, trial):
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        slot = f["pos"][use]
        delay = f["delay"][use]
    y = label(slot[:, 0], np.searchsorted(EDGES, delay[:, 0], side="right"), 4)
    h = label(slot[:, 1], (delay[:, 1] >= 64).astype(int), 2)
    kills = {}
    hits = {}
    edges = {}
    all_ = r >= 0

    def keep(key, p):
        kills[key] = event(p, y)
        edges[key] = p.reshape(n, 2, 2, 50).sum(2)

    quiet, pine = base(split, r)
    keep("north", quiet)
    models = MAIN + (TEST if split == "strict" else ())
    for key in models:
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            p = f["p260"].astype(float)
            keep(key, p)
            if key != "direct":
                hits[key] = event(f["hit260"].astype(float), h)
            if key == "team":
                keep("short", f["p100"].astype(float))
    tests = [("blank", "team"), ("blank", "full"), ("short", "team"), ("team", "full"), ("north", "team")]
    tests.extend((k, "full" if k in ("stale", "swap") else "team") for k in TEST if k in models)
    if "path" in models:
        tests.extend([("blank", "path"), ("path", "shape")])
    checks(rows, split, frame, "kill", kills, tests, all_)
    checks(rows, split, frame, "damage", hits, [(k, l) for k, l in tests if k in hits and l in hits], all_)
    # Compare who and when among available alternatives, still charging
    # incidence errors on every pause for the primary measurements.
    truth = y.reshape(n, 2, 2, 50).sum(2)
    candidates = {"pine": pine, "team": edges["team"], "full": edges["full"], "blank": edges["blank"]}

    def replace(mass, after):
        return norm(mass, 2) * after.sum(2, keepdims=True)

    for k in ["team", "full", "blank"]:
        p = edges[k]
        candidates["time_" + k] = replace(pine, p)
        candidates["actor_" + k] = replace(p, pine)
        candidates["half_" + k] = 0.5 * (pine + p)
    p = edges["team"].reshape(n, 4, 25)
    q = pine.reshape(n, 4, 25)
    candidates["within"] = replace(p, q).reshape(n, 2, 50)
    candidates["side"] = replace(q, p).reshape(n, 2, 50)
    candidates["identity"] = 0.5 * (pine + candidates["within"])
    candidates["limited"] = 0.75 * pine + 0.25 * edges["team"]
    candidates["timed"] = 0.75 * pine + 0.25 * candidates["time_team"]
    live = z["live"][use]
    peer = np.where(live, rotate(live), np.arange(10))
    slotmap = peer[:, I] * 5 + peer[:, J] % 5
    wrong = np.take_along_axis(edges["team"], slotmap[:, None], 2)
    candidates["rotate"] = 0.5 * (pine + wrong)
    np.testing.assert_allclose(candidates["rotate"].sum(2), candidates["half_team"].sum(2))
    with np.load(reply(split, "linked")) as f:
        np.testing.assert_array_equal(r, f["r"])
        response = f["cond"].astype(float)
    with np.load(guard(split, "guard")) as f:
        np.testing.assert_array_equal(r, f["r"])
        coarse = f["fight"].astype(float)
    outcome = np.eye(29)[z["code"][use]]
    law = {}

    def metrics(p):
        e = p - outcome
        return dict(
            sequence=np.square(e).sum(1),
            trade=(e @ (RESPONSE == 2)) ** 2,
            repeat=(e @ (RESPONSE == 1)) ** 2,
            fall=(e @ (FIGHT >= 3)) ** 2,
            late=e[:, 15:].sum(1) ** 2,
        )

    valid = live[:, I] & live[:, J]
    main = {}
    who = {}
    conditional = {}
    for k, p in candidates.items():
        assert not p[:, 0][~valid].any() and not p[:, 1][~valid].any()
        mass = forecast(p, response)
        law[k] = mass
        main[k] = dict(**event(p, truth), **metrics(mass))
        law["mix_" + k] = 0.9 * mass + 0.1 * coarse
        who[k] = metrics(law["mix_" + k])
        conditional[k] = event(norm(p, (1, 2)), truth)
    tests = [("pine", k) for k in candidates if k != "pine"]
    tests.extend([("half_blank", "half_team"), ("rotate", "half_team"), ("half_team", "half_full")])
    checks(rows, split, frame, "branch", main, tests, all_)
    checks(rows, split, frame, "with_guard", who, tests, all_)
    checks(rows, split, frame, "conditional", conditional, tests, slot[:, 0] < 50)
    target = np.eye(6)[z["target"][use]]
    with np.load(payoff(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        price = f["branch"]
        count = f["count"]
    v = {k: integrate(m, price) for k, m in law.items() if k.startswith("mix_")}
    v["count"] = integrate(law["mix_pine"] @ COUNTS, count)
    for policy in ["review", "clock"]:
        checks(
            rows,
            split,
            frame,
            "value",
            {k: loss(p, target) for k, p in v.items()},
            [("mix_pine", k) for k in v if k != "mix_pine"],
            all_,
            policy,
        )
        with np.load(OUT / f"reedscore-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            ref = f["short"]
        adjusted = {"short": ref}
        for k, p in v.items():
            if k in ("mix_pine", "count"):
                continue
            tilted = shift(ref, p, v["mix_pine"], 0.5)
            adjusted[k] = tilted
            if k == "mix_half_team":
                flow = ref @ LINK
                odds = ref[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
                adjusted["win_only"] = joint(flow, odds, tilted @ WIN)
        for p in adjusted.values():
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
            assert p.min() >= -1e-7
        checks(
            rows,
            split,
            frame,
            "transfer",
            {k: loss(p, target) for k, p in adjusted.items()},
            [("short", k) for k in adjusted if k != "short"],
            all_,
            policy,
        )
        if not trial:
            np.savez(OUT / f"shoalscore-{split}-{policy}-local.npz", r=r, **adjusted)
    if not trial:
        np.savez(OUT / f"shoalscore-{split}-local.npz", r=r, **law)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial", action="store_true")
    trial = p.parse_args().trial
    d = development()[0]
    z = read()
    rows = []
    for split in ("strict",) if trial else SPLITS:
        run(z, d, split, rows, trial)
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("shoaltrial.csv" if trial else "shoalscore.csv"), index=False, float_format="%.10f")
    print(
        df.query(
            "split=='strict' and policy=='review' and ((scope in ['kill','damage'] "
            "and task in ['ordered','victim'] and ref in ['north','blank','path','shape','team']) or "
            "(scope=='with_guard' and task=='sequence' and ref=='pine') or "
            "(scope=='transfer' and model=='mix_half_team'))"
        )
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Tarn route, timing and response transfer on development recordings.

Evaluate first-shot damage and first-kill forecasts, including no event.
Transfer only the two-window kill probability, keeping Pine assignments.
Also replace the response and survival conditional with Tarn's current
model, holding the 10% Guard mixture and North pricing fixed. Shift the
Shoalwatch forecast by half the change in log probability. No selection
on future events. Paired series intervals hold the models fixed.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE
from larchnet16 import path as larch
from marshmix16 import norm
from northearly16 import integrate, shift
from northearly16 import path as price
from northprior16 import forecast
from oaknet16 import read
from pinescore16 import loss
from reednet16 import path as guard
from shoalnet16 import path as old
from shoalscore16 import EDGES, checks, event, label
from tarnnet16 import first
from tarnnet16 import path as response
from tarnscore16 import score29
from tarnwave16 import MAIN, SPLITS, TEST, path


def run(z, d, s, rows):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"][use], r)
        slot = f["pos"][use]
        delay = f["delay"][use]
    y = label(slot[:, 0], np.searchsorted(EDGES, delay[:, 0], side="right"), 4)
    h = label(slot[:, 1], (delay[:, 1] >= 64).astype(int), 2)
    p = first(s, r)

    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[key].astype(float)

    test = TEST if s == "strict" else ()
    g = get(guard(s, "guard"), "fight")
    cond = get(larch(s, "linked"), "cond")
    alt = get(response(s, "current"), "cond")
    kill = {}
    hit = {}
    law = {}
    for k in ("team", *MAIN, *test):
        file = old(s, k) if k == "team" else path(s, k)
        v = get(file, "p260")
        kill[k] = event(v, y)
        if k != "direct":
            hit[k] = event(get(file, "hit260"), h)
        a = norm(p, 2) * v.reshape(n, 2, -1).sum(2, keepdims=True)
        law[k] = 0.9 * forecast(a, cond) + 0.1 * g
        if k in MAIN or k == "team":
            law[k + "_new"] = 0.9 * forecast(a, alt) + 0.1 * g
            law[k + "_half"] = 0.5 * (law[k] + law[k + "_new"])
    np.testing.assert_allclose(law["team"], get(OUT / f"shoalscore-{s}-local.npz", "mix_time_team"), atol=1e-7)
    np.testing.assert_allclose(law["team_new"], get(OUT / f"tarnscore-{s}-local.npz", "current"), atol=1e-7)
    tests = [("team", k) for k in MAIN] + [("air", "nav"), ("nav", "focus")]
    tests += [(k, "focus" if k in ("prior", "rotate") else "nav") for k in test]
    checks(rows, s, frame, "kill", kill, tests, r >= 0)
    checks(rows, s, frame, "damage", hit, [a for a in tests if a[0] != "direct"], r >= 0)
    truth = np.eye(29)[z["code"][use]]
    variants = tests + [("team", k + tag) for k in MAIN for tag in ("_new", "_half")]
    checks(rows, s, frame, "sequence", {k: score29(q, truth) for k, q in law.items()}, variants, r >= 0)
    values = get(price(s), "branch")
    target = np.eye(6)[z["target"][use]]
    transfers = {k: integrate(q, values) for k, q in law.items() if k not in TEST}
    for policy in ("clock", "review"):
        prev = get(OUT / f"shoalwatch-{s}-{policy}-local.npz", "step2")
        adjusted = {k: shift(prev, q, transfers["team"], 0.5) for k, q in transfers.items()}
        np.testing.assert_allclose(prev, adjusted["team"], atol=1e-7)
        checks(
            rows,
            s,
            frame,
            "transfer",
            {k: loss(v, target) for k, v in adjusted.items()},
            [a for a in variants if a[0] not in TEST],
            r >= 0,
            policy,
        )
    np.savez(OUT / f"tarnmass-{s}-local.npz", r=r, **{k: law[k] for k in transfers})


if __name__ == "__main__":
    z = read()
    d = development()[0]
    rows = []
    for s in SPLITS:
        run(z, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tarnmass.csv", index=False, float_format="%.10f")

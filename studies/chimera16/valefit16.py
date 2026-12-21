"""Separate the probability of a trade from identifying the return pair.

The strict and refit panels reuse Umber timing and Pine actor shares.
Project the same possible openers for every model. Recover the ordered
return-pair distribution already integrated by the GPU and normalize
only its total mass. Test substitution of the likelihood of any trade
or the identities separately at the original clock. Retain an outside
alternative for no trade. All event-conditional diagnostics in the parent
routine stay separate. Local development only.
"""

import numpy as np
import pandas as pd
import valenet16 as before
import valerelay16 as relay
from history16 import OUT, development
from islegrid16 import FILE
from marshmix16 import norm
from oaknet16 import read
from reednet16 import RESPONSE
from shoalscore16 import checks
from tarnscore16 import pair
from valescore16 import run


def swap(z, d, s, rows):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        b = f["pos"][use, 2]
    truth = np.eye(51)[b, :50] * (RESPONSE[z["code"][use]] == 2)[:, None]
    keys = ("current", "drive", *relay.MAIN)
    predictions = {}
    for k in keys:
        source = relay.path if k in relay.MAIN else before.path
        with np.load(source(s, k)) as f:
            np.testing.assert_array_equal(r, f["r"])
            p = f["returns"].astype(float)
        assert p.min() >= 0 and p.sum(1).max() <= 1.000001
        predictions[k] = p
    fixed = predictions["drive"]
    tests = []
    for k in ("member", "pool", "both"):
        a = predictions[k]
        for what, v in [
            ("incidence", norm(fixed, 1) * a.sum(1, keepdims=True)),
            ("assignment", norm(a, 1) * fixed.sum(1, keepdims=True)),
        ]:
            tag = k + "_" + what
            predictions[tag] = v
            tests.extend([("drive", tag), (tag, k)])
    predictions["blend"] = np.mean([predictions[k] for k in keys], axis=0)
    tests.extend([("drive", "blend"), ("current", "blend")])
    masks = {"projected": r >= 0}
    if s == "strict":
        with np.load(OUT / "valeline-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"][use])
            ray = f["probe"][use]
        masks["wide"] = ray[:, :, 3].max(1) > 0
        masks["no_guard_line"] = ray[:, :, 0].max(1) == 0
    book = {k: pair(v, truth) for k, v in predictions.items()}
    for scope, mask in masks.items():
        checks(rows, s, frame, scope, book, tests, mask)
    np.savez(OUT / f"valeassign-{s}-local.npz", r=r, **{k: predictions[k] for k in (*keys, "blend")})


if __name__ == "__main__":
    z = read()
    d = development()[0]
    rows = []
    for s in relay.SPLITS:
        run(z, d, s, rows, relay, "valefit")
        swap(z, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "valefit.csv", index=False, float_format="%.10f")

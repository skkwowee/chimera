"""Compare prospective site, occupancy and win forecasts on development.

Wake readout and Yarn share the 29-way opening fight, trade and survival
model and all held players. The primary site metric includes plants and
ends. 'Continuing' and 'count' describe calibration under the stated
conditioning event. Never feed realized continuation to the prospective
forecast. Wake's count baseline uses its averaged player probabilities.
For Yarn, also recompute counts from averaged marginals to separate
averaging choices. Substitute the same 10% component in the combined
sequence. Inspect direct outcomes and a quarter log shift to Wake watch.
Positive gain favors the second entry. Series resampling holds all
development choices fixed. No reserved data.
"""

import numpy as np
import pandas as pd
import yarnnet16 as model
from history16 import OUT, development
from northearly16 import shift
from oaknet16 import read
from pinescore16 import loss
from shoalscore16 import checks
from tarnscore16 import score29
from wakesite16 import path as previous


def cohort(p):
    count = np.ones((*p.shape[:-1], 1))
    for u in np.moveaxis(p, -1, 0):
        arr = count * u[..., None]
        count = np.concatenate([count - arr, np.zeros_like(arr[..., :1])], -1)
        count[..., 1:] += arr
    np.testing.assert_allclose(count.sum(-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(count @ np.arange(6), p.sum(-1), atol=1e-6)
    return count


def counts(p, y):
    d = p - y
    b = np.square(d).sum(2)
    size = d @ np.arange(6)
    return dict(
        t=b[:, 0],
        ct=b[:, 1],
        mse=np.square(size).mean(1),
        crowd=np.square(d[:, :, 2:].sum(2)).mean(1),
        edge=np.square(size[:, 0] - size[:, 1]),
    )


def scores(p, y):
    d = p - y
    return dict(site=np.square(d).sum(1), empty=d[:, 0] ** 2, carrier=d[:, 2:4].sum(1) ** 2, edge=d[:, 3] ** 2)


def run(z, d, s, rows):
    m = z[s + "_test"].any(0)
    r = z["r"][m]
    frame = d.iloc[r].reset_index(drop=True)
    n = len(r)
    live = z["live"][m]
    y = np.eye(7)[z["site"][m]]
    target = np.eye(6)[z["target"][m]]
    truth = np.eye(29)[z["code"][m]]
    known = z["known"][m]
    cont = (z["site"][m] < 4) & known
    number = np.eye(6)[z["aux"][m, :, 0].reshape(n, 2, 5).sum(-1)]
    arch = model.MAIN + (model.TEST if s == "strict" else ())
    pairs = [("wake", k) for k in model.MAIN] + [("half", "full"), ("full", "pack")]
    if s == "strict":
        pairs += [(k, "full") for k in model.TEST] + [("count", "pack"), ("wake", "count")]

    def get(file):
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            return {k: f[k].astype(float) for k in f.files if k != "r"}

    base = get(previous(s, "readout"))
    with np.load(OUT / f"wakefit-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        fixed = f["readout"] - 0.1 * base["fight"]
    assert fixed.min() > -1e-7
    sites = {}
    ongoing = {}
    direct = {}
    census = {}
    avg = {}
    actor = {}
    fights = {}
    pred = {}
    priors = {}
    for k in ("wake", *arch):
        a = base if k == "wake" else get(model.path(s, k))
        p = a["site"]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(p, a["chain"].sum(2), atol=1e-6)
        sites[k] = dict(
            **scores(p, y), plant=(p[:, 4] - y[:, 4]) ** 2, terminal=(p[:, 5:].sum(1) - y[:, 5:].sum(1)) ** 2
        )
        c = p[:, :4] / p[:, :4].sum(1, keepdims=True).clip(min=1e-12)
        ongoing[k] = scores(c, y[:, :4])
        priors[k] = scores(a.get("mechanism", c), y[:, :4])
        prob = (a["fate"][:, :, 3] / (1 - a["fate"][:, :, 1]).clip(min=1e-6)).clip(0, 1) * live
        implied = cohort(prob.reshape(n, 2, 5))
        avg[k] = counts(implied, number)
        census[k] = counts(a.get("count", implied), number)
        delta = a["actor"][:, :, :2] - z["aux"][m, :, :2]
        reach, losses = (np.square(delta).sum(1) / live.sum(1)[:, None]).T
        actor[k] = dict(reach=reach, death=losses)
        mix = fixed + 0.1 * a["fight"]
        np.testing.assert_allclose(mix.sum(1), 1, atol=1e-6)
        fights[k] = score29(mix, truth)
        direct["head_" + k] = loss(a["direct"], target)
        direct[k] = loss(a["chain"].sum(1), target)
        if k in ("wake", *model.MAIN):
            pred[k] = (mix[..., None] * a["byfight"]).sum(1)
    if s == "strict":
        direct["pure"] = loss(get(previous(s, "pure"))["direct"], target)
    for scope, bank, sel in [
        ("site", sites, known),
        ("continuing", ongoing, cont),
        ("prior", priors, cont),
        ("count", census, cont),
        ("mean", avg, cont),
        ("actor", actor, known),
        ("mixed", fights, r >= 0),
    ]:
        checks(rows, s, frame, scope, bank, pairs, sel)
    tests = pairs + [("head_" + k, k) for k in pred]
    if s == "strict":
        tests.extend([("pure", k) for k in pred])
    for policy in ("review", "clock"):
        checks(rows, s, frame, "game", direct, tests, r >= 0, policy)
        with np.load(OUT / f"wakeflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            watch = f["watch"]
        forecasts = {k: shift(watch, p, pred["wake"], 0.25) for k, p in pred.items()}
        np.testing.assert_allclose(forecasts["wake"], watch, atol=1e-7)
        checks(
            rows,
            s,
            frame,
            "transfer",
            {k: loss(v, target) for k, v in forecasts.items()},
            [("wake", k) for k in model.MAIN],
            r >= 0,
            policy,
        )


def main():
    z = read()
    d = development()[0]
    rows = []
    for s in model.SPLITS:
        run(z, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "yarnscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

"""Price battlefield position alongside losses at impact. Development only.

Each living actor can die, survive near the site with the largest
T pressure at impact, or survive away from it. Compare two and five
seconds at the same cutoff. Near means within 500 navigation units.
Fit realized count and location effects within each development
training fold and integrate the held predictions over all possible
team counts. Conditional independence across actors. The 21 by 21
table includes implausible scenarios such as losing both teams.
Direct and the original mechanical deaths are checked against fordvalue.
Mix uses the old 2s death risks and the new conditional site probabilities.
Site, movement and survival forecasts use only present or past observations.
The train-only targets include ground truth future outcomes. These
differences have no causal interpretation.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import SPLITS
from deltavalue16 import context
from estuaryvalue16 import standard, variants
from fordvalue16 import solution
from grovegrid16 import FILE
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from scipy.special import expit
from volleyfirst16 import folds

TALLY = np.array([(i, j) for i in range(6) for j in range(6 - i)])
CONFIG = [(1, False), (1, True), (2, False), (2, True)]


def factors(n, m, t, c, a, b):
    return np.stack(
        np.broadcast_arrays(
            3 * (c - t),
            c + t,
            4 * (c / m - t / n),
            2 * ((c == m).astype(float) - (t == n)),
            (c - t) * (n == m),
            2 * a,
            2 * b,
            2 * ((a > 0) & (b == 0)),
            2 * ((b > 0) & (a == 0)),
            (a - b) * (t == c),
            a * b,
        ),
        axis=-1,
    )


def surfaces(d, h, z, split, y):
    raw, here, geo, vital, _ = context(d, h, z)
    pool, _ = variants(z)
    r = z["r"]
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    alive = z["live"].reshape(-1, 2, 5).sum(2)

    winner = d.win.to_numpy(float)
    truth = {}
    for k, add in CONFIG:
        num = y[:, :, k, :].reshape(len(r), 2, 5, -1).sum(2)
        terms = factors(*alive.T, *num[:, :, 0].T, *num[:, :, 7].T)
        truth[k, add] = terms[:, : 11 if add else 5]
    direct = np.full(len(r), np.nan)
    out = {key: np.full((len(r), val.shape[1] + 1), np.nan) for key, val in truth.items()}
    for step, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], winner[r[a]], 140, prior[a])
        x = np.c_[base, 0.2 * standard(pool["focal"], a), 0.2 * standard(pool["away"], a)]
        eta = prior + base @ beta
        assert np.isnan(direct[b]).all()
        direct[b] = expit(eta[b] + x[b] @ solution(x[a], winner[r[a]], beta, eta[a]))

        for key, v in truth.items():
            delta = solution(np.c_[x[a], v[a]], winner[r[a]], beta, eta[a])
            width = x.shape[1]
            out[key][b, 1:] = delta[width:]
            out[key][b, 0] = eta[b] + x[b] @ delta[:width]
        if step % 15 == 0:
            print(step, flush=True)
    assert np.array_equal(np.isfinite(direct), use)
    return use, direct[use], {k: v[use] for k, v in out.items()}


def distribution(p, q):
    assert np.all(p + q < 1.00001) and np.all(q >= 0) and np.all(p >= 0)
    v = np.zeros((len(p), 6, 6))
    v[:, 0, 0] = 1
    for a, b in zip(p.T, q.T, strict=True):
        x = a[:, None, None]
        y = b[:, None, None]
        w = v * (1 - x - y).clip(min=0)
        w[:, 1:] += v[:, :-1] * x
        w[:, :, 1:] += v[:, :, :-1] * y
        v = w
    z = v[:, TALLY[:, 0], TALLY[:, 1]]
    np.testing.assert_allclose(z.sum(1), 1, atol=2e-6)
    return z


def integrate(live, pred, old, params):
    n = len(live)
    alive = live.reshape(n, 2, 5).sum(2)
    result = {}
    t, a = TALLY.T[:, :, None]
    c, b = TALLY.T
    for ids in np.array_split(np.arange(n), max(n // 500, 1)):
        totals = alive[ids].T[:, :, None, None]
        grid = factors(*totals, t, c, a, b)
        tables = {
            key: expit(v[ids, 0, None, None] + np.einsum("ijkl,il->ijk", grid[:, :, :, : v.shape[1] - 1], v[ids, 1:]))
            for key, v in params.items()
        }
        for k in (1, 2):
            models = {key: (v[ids, :, k, 0] * live[ids], v[ids, :, k, 7] * live[ids]) for key, v in pred.items()}
            if k == 1:
                d, q = models["drive"]
                models["mix"] = (old[ids], q * (1 - old[ids]) / (1 - d).clip(min=1e-7))
            for key, (p, q) in models.items():
                left = distribution(p[:, :5], q[:, :5])
                right = distribution(p[:, 5:], q[:, 5:])
                for add in (False, True):
                    name = f"{key}_{[0, 2, 5][k]}" + ("_site" if add else "_count")
                    val = np.einsum("ni,nij,nj->n", left, tables[k, add], right)
                    result.setdefault(name, np.empty(n))[ids] = val
    return result


def build(split):
    d, h = development()[:2]
    z = read()
    with np.load(FILE) as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(z[k], f[k])
        y = f["y"]
    use, direct, params = surfaces(d, h, z, split, y)
    r = z["r"][use]
    tick = z["tick"][use]
    live = z["live"][use]

    def load(k):
        with np.load(OUT / f"{k}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["tick"], tick)
            return dict(f)

    baseline = load("fordvalue-" + split)
    np.testing.assert_allclose(baseline["direct"], direct, atol=1e-7)
    old = load(f"estuarynet-{split}-mechanics")["player224"][:, :, 0].astype(float) * live
    pred = {
        key: load(f"grovenet-{split}-{key}")["actor224"].astype(float)
        for key in ["drive", "local", "stale", "peer", "muted", "plain", "holder", "pretend", "hidden"]
    }
    scores = integrate(live, pred, old, params)
    np.testing.assert_allclose(scores["mix_2_count"], baseline["mechanics"], atol=1e-7)
    scores["direct"] = direct
    scores["counts"] = baseline["mechanics"]
    scores["net"] = load(f"grovenet-{split}-drive")["win224"]
    if split == "strict":
        scores["hybrid"] = baseline["hybrid"]
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez(OUT / f"grovevalue-{split}-local.npz", r=r, tick=tick, **scores)


def score():
    rows = []
    d = development()[0]
    for split in SPLITS:
        with np.load(OUT / f"grovevalue-{split}-local.npz") as f:
            values = dict(f)
        r = values.pop("r")
        tick = values.pop("tick")
        frame = d.iloc[r]
        ids = np.arange(len(r))
        firsts = first(r >= 0, r, tick)
        scopes = dict(all=ids, first=firsts)
        if split == "strict":
            scopes["later"] = np.setdiff1d(ids, firsts)
        for scope, i in scopes.items():
            sample = frame.iloc[i]
            w = weights(sample)
            y = sample.win.to_numpy(float)
            loss = {k: (v[i] - y) ** 2 for k, v in values.items()}
            for key in values:
                if not key.endswith("_site"):
                    continue
                refs = [key.replace("_site", "_count"), "counts"]
                if key.startswith(("drive", "holder")):
                    refs += ["direct", "net"]
                if key == "drive_5_site":
                    refs += ["drive_2_site", "peer_5_site", "muted_5_site", "plain_5_site"]
                if key == "holder_5_site":
                    refs += ["drive_5_site", "pretend_5_site", "hidden_5_site"]
                if split == "strict" and key in ("holder_5_site", "mix_2_site"):
                    refs += ["hybrid"]
                for ref in refs:
                    diff = loss[ref] - loss[key]
                    ci = compare(sample, diff, w)
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            n=len(i),
                            ref=ref,
                            model=key,
                            base=w @ loss[ref],
                            score=w @ loss[key],
                            gain=w @ diff,
                            forecast=w @ values[key][i],
                            observed=w @ y,
                            low=ci["series_low"],
                            high=ci["series_high"],
                        )
                    )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "grovevalue.csv", index=False, float_format="%.9f")
    print(tab[(tab.split == "strict") & (tab.scope == "all") & tab.ref.str.endswith("_count")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()

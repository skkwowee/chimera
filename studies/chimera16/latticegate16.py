"""Separate the chance of a fight from its full conditional matching.

Lift ten-player competing rates to a distribution on matchings with
the same edge marginals via maximum entropy. Also replace just the
empty-set mass with the rate or direct estimate. No new outcome fit.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development
from latticefit16 import bank, compiler, law
from prismmatch16 import COUNT, MATCH
from scipy.special import logit
from strandfit16 import SPLITS


def lift(p, valid, fn):
    a = p.reshape(-1, 5, 5)
    assert np.all(p[~valid] < 1e-10)
    # Tree inverse, then correct for cycles by damped updates to log odds.
    mass = (1 - a.sum(1, keepdims=True)) * (1 - a.sum(2, keepdims=True))
    x = np.log((a * (1 - a)).clip(min=1e-30) / mass.clip(min=1e-30)).reshape(-1, 25)
    rows = np.arange(len(x))
    err = np.zeros(len(x))
    for _ in range(120):
        _, v, _ = fn(x[rows], valid[rows], np.zeros(6))
        err[rows] = np.max(np.abs(v - p[rows]), 1)
        bad = err[rows] > 1e-8
        if not bad.any():
            break
        rows = rows[bad]
        delta = logit(p[rows].clip(1e-25, 1 - 1e-13)) - logit(v[bad].clip(1e-25, 1 - 1e-13))
        x[rows] += 0.55 * np.where(valid[rows], delta, 0)
    print("max marginal error", err.max(), (err > 1e-6).sum(), flush=True)
    assert err.max() < 1e-5
    return x


def replace(p, blank):
    den = p[:, 1:].sum(1)
    assert np.all(den > 0)
    out = p * ((1 - blank) / den)[:, None]
    out[:, 0] = blank
    return out


def run(split, d, fn):
    z = bank(split, "count")
    r = z["r"]
    with np.load(OUT / f"prismflow-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        geo = f["geo"][:, -1]
        score = lift(f["reciprocal"], z["valid"], fn)
    alt = dict(score=score, valid=z["valid"], delta=np.zeros_like(z["delta"]))
    if split == "strict":
        with np.load(OUT / "edgejoint-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            direct = f["full"][:, -1]
    losses = {}
    for start in range(0, len(r), 384):
        u = slice(start, start + 384)
        base = law(z, u)
        lifted = law(alt, u)
        methods = dict(count=base, gate=replace(base, geo[u]), entropy=lifted, race=replace(lifted, geo[u]))
        if split == "strict":
            methods.update(direct_count=replace(base, direct[u]), direct_entropy=replace(lifted, direct[u]))
        for key, m in methods.items():
            np.testing.assert_allclose(m.sum(1), 1)
            ids = z["ids"][u]
            hit = m[np.arange(len(m)), ids]
            losses.setdefault(key, []).append(
                dict(
                    exact=(m * m).sum(1) + 1 - 2 * hit,
                    nll=-np.log(hit.clip(min=1e-50)),
                    pair=((m @ MATCH - z["y"][u]) ** 2).sum(1),
                    counts=((m @ COUNT - COUNT[ids]) ** 2).sum(1),
                    any=(m[:, 0] - (ids == 0)) ** 2,
                )
            )
    np.savez(OUT / f"latticegate-{split}-local.npz", r=r, score=score, blank=geo)
    rows = []
    w = np.ones(len(r)) / len(r)
    fr = d.iloc[r]
    for key in losses:
        if key == "count":
            continue
        for task in losses[key][0]:
            a, b = [np.concatenate([q[task] for q in losses[k]]) for k in ("count", key)]
            rows.append(
                dict(
                    split=split,
                    model=key,
                    task=task,
                    n=len(r),
                    base=w @ a,
                    score=w @ b,
                    gain=w @ (a - b),
                    **compare(fr, a - b, w),
                )
            )
    return rows


def main():
    fn = compiler()
    d = development()[0]
    df = pd.DataFrame([row for split in SPLITS for row in run(split, d, fn)])
    df.to_csv(OUT / "latticegate.csv", index=False)
    print(df.query("task=='exact' or (split=='strict' and task=='pair')").iloc[:, :7].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

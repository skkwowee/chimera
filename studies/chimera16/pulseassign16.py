"""Score whole assignments with exchange time and first damager.

Use previous geometric-rate or time-dependent first-encounter marginals
to fit the corresponding maximum entropy distribution over possible
disjoint matchings. Conditional on a matching, the time and initiator
marks on different pairs are independent. Sum squared probabilities
exactly by another partition pass with the marked weights squared and
summed. This avoids enumerating up to four marks per selected pair.
Equal ticks follow the earlier stable index and T-first conventions.
All inputs are predictions made at the regular preplant pause.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development
from latticefit16 import compiler, law
from latticegate16 import lift
from latticekill16 import targets
from prismmatch16 import MATCH, read
from scipy.special import logit
from strandfit16 import SPLITS


def path(split):
    return OUT / f"pulseassign-{split}-local.npz"


def refine(fn, p, valid):
    s = lift(p, valid, fn)
    rows = np.arange(len(p))
    for _ in range(500):
        _, m, _ = fn(s[rows], valid[rows], np.zeros(6))
        bad = abs(m - p[rows]).max(1) > 1e-9
        if not bad.any():
            break
        rows = rows[bad]
        change = logit(p[rows].clip(1e-28, 1 - 1e-13)) - logit(m[bad].clip(1e-28, 1 - 1e-13))
        s[rows] += np.where(valid[rows], 0.55 * change, 0)
    _, prob, _ = fn(s, valid, np.zeros(6))
    err = abs(prob - p).max()
    assert err < 1e-5
    print("maximum marginal discrepancy", err, flush=True)
    return s, prob


def exact(fn, z, s, marks, truth):
    valid = z["valid"]
    y = z["y"]
    log = fn(s, valid, np.zeros(6))[0]
    square_score = 2 * s + np.log((marks * marks).sum(2))
    norm = fn(square_score, valid, np.zeros(6))[0]
    ss = np.exp(norm - 2 * log)
    index = truth[:, :, None]
    prob = np.take_along_axis(marks, index, axis=2)[:, :, 0]
    nll = log - ((s + np.log(prob.clip(min=1e-90))) * y).sum(1)
    hit = np.exp(-nll)
    # Independently integrate the marked matching by enumeration.
    ix = np.linspace(0, len(s) - 1, 113, dtype=int)
    q = law(dict(score=s, valid=valid, delta=np.zeros((len(s), 6))), ix)
    coeff = np.exp(np.log((marks[ix] ** 2).sum(2)) @ MATCH.T)
    np.testing.assert_allclose(ss[ix], ((q * q) * coeff).sum(1), atol=1e-10)
    np.testing.assert_allclose(
        hit[ix], q[np.arange(len(ix)), z["ids"][ix]] * np.where(y[ix], prob[ix], 1).prod(1), atol=1e-10
    )
    return 1 - 2 * hit + ss, nll


def conditional(joint):
    mass = joint.sum(2, keepdims=True)
    return np.divide(joint, mass, out=np.full_like(joint, 1 / joint.shape[2]), where=mass > 0)


def run(d, t, split, fn):
    z = read(split)
    r = z["r"]
    m = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(r, t["r"][m])
    with np.load(OUT / f"apexclock-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        total = f["fused"].sum(1)
        a, b = sides(f["who"].swapaxes(1, 2))
        q = conditional(np.stack([a, b], 3).reshape(len(r), 25, 4))
        np.testing.assert_allclose((a + b).sum(2), total)
        time = conditional(f["constant"].swapaxes(1, 2))
    score, prob = refine(fn, total, z["valid"])
    with np.load(OUT / f"latticegate-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        old = f["score"]
    with np.load(OUT / f"latticebalance-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        orientation = np.stack([f["who"], 1 - f["who"]], 2)
    np.savez(path(split), r=r, score=score, prob=prob, marks=q, valid=z["valid"])
    prior = (time[:, :, :, None] * orientation[:, :, None, :]).reshape(q.shape)
    alt = q.reshape(len(r), 25, 2, 2)
    product = (alt.sum(2, keepdims=True) * alt.sum(3, keepdims=True)).reshape(q.shape)
    phase = (t["lead"][m] >= 64).astype(int)
    side = (~t["order"][m]).astype(int)
    methods = dict(
        prior=(old, prior), marks=(old, q), shared=(score, prior), separate=(score, product), timed=(score, q)
    )
    results = {}
    for key, (s, p) in methods.items():
        results[key] = {}
        for name, dist, label in [
            ("set", np.ones_like(p[:, :, :1]), phase * 0),
            ("time", p.reshape(len(r), 25, 2, 2).sum(3), phase),
            ("full", p, 2 * phase + side),
        ]:
            np.testing.assert_allclose(dist.sum(2), 1)
            loss, nll = exact(fn, z, s, dist, label)
            results[key][name] = loss
            if name == "full":
                results[key]["nll"] = nll
    rows = []
    for scope, u in [("all", r >= 0), ("unique", ~t["tie"][m])]:
        fr = d.iloc[r[u]]
        w = np.ones(len(fr)) / len(fr)
        for key in ["prior", "marks", "shared", "separate"]:
            for name, v in results[key].items():
                if (name == "set" and key != "prior") or (name == "time" and key == "separate"):
                    continue
                x = v[u]
                y = results["timed"][name][u]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=key,
                        task=name,
                        n=len(fr),
                        base=w @ x,
                        score=w @ y,
                        gain=w @ (x - y),
                        **compare(fr, x - y, w),
                    )
                )
    print(split, flush=True)
    return rows


def main():
    d = development()[0]
    t = targets()
    fn = compiler()
    out = pd.DataFrame([row for split in SPLITS for row in run(d, t, split, fn)])
    out.to_csv(OUT / "pulseassign.csv", index=False)
    print(
        out.query("scope=='all' and (split=='strict' or (ref=='prior' and task=='full'))")
        .iloc[:, :8]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

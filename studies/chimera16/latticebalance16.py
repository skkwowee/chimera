"""Price simultaneous first-hit counts using the entropy model.

Keep the prior conditional damage direction identical. Only change
the distribution on feasible assignments. Check against the target
edge marginals on every clock. The strict-only direct activation
control changes only the probability of the empty assignment.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development
from latticefit16 import law
from prismbalance16 import NET, C, T, counts, observed, path
from prismmatch16 import COUNT, MATCH, read
from reticleevent16 import data
from strandfit16 import SPLITS


def dest(split):
    return OUT / f"latticebalance-{split}-local.npz"


def run(split, d, t):
    z = read(split)
    r = z["r"]
    idx = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(r, t["r"][idx])
    a, b, tie = observed(z["y"], t["hurt"][idx])
    with np.load(path(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        who = f["who"]
        old = f["joint"]
    with np.load(OUT / f"latticegate-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        z.update(score=f["score"], delta=np.zeros((len(r), 6)))
    prob = np.zeros_like(who)
    q = np.zeros_like(old)
    for i in range(0, len(r), 512):
        u = slice(i, i + 512)
        p = law(z, u)
        q[u] = counts(np.exp(z["score"][u]) * z["valid"][u], who[u])
        prob[u] = p @ MATCH
        np.testing.assert_allclose(q[u].reshape(-1, 36) @ np.eye(6)[(T + C).clip(max=5).ravel()], p @ COUNT, atol=1e-9)
        np.testing.assert_allclose((q[u] * T).sum((1, 2)), (prob[u] * who[u]).sum(1), atol=1e-9)
    with np.load(OUT / f"prismflow-{split}-local.npz") as f:
        np.testing.assert_allclose(prob, f["reciprocal"], rtol=0, atol=1e-5)
    methods = dict(prior=old, entropy=q, reverse=q.transpose(0, 2, 1))
    if split == "strict":
        with np.load(OUT / "edgejoint-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            blank = f["full"][:, -1]
        adj = (1 - blank) / (1 - q[:, 0, 0])
        new = q * adj[:, None, None]
        new[:, 0, 0] = blank
        np.testing.assert_allclose(new.sum((1, 2)), 1)
        methods["direct_entropy"] = new
    np.savez(dest(split), r=r, prob=prob, who=who, **methods)
    rows = []
    for scope, m in dict(all=r >= 0, unique=~(tie | z["tie"])).items():
        fr = d.iloc[r[m]]
        w = np.ones(len(fr)) / len(fr)
        for task, proj in [("net", NET), ("counts", np.eye(36))]:
            target = proj[6 * a + b]
            loss = {k: ((p.reshape(-1, 36) @ proj - target) ** 2).sum(1)[m] for k, p in methods.items()}
            for ref, key in [("prior", "entropy"), ("reverse", "entropy"), ("entropy", "direct_entropy")]:
                if key not in methods:
                    continue
                x, y = loss[ref], loss[key]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(fr),
                        base=w @ x,
                        score=w @ y,
                        gain=w @ (x - y),
                        **compare(fr, x - y, w),
                    )
                )
    return rows


def main():
    d = development()[0]
    t = data()
    df = pd.DataFrame([v for s in SPLITS for v in run(s, d, t)])
    df.to_csv(OUT / "latticebalance.csv", index=False)
    print(df.query("scope=='all' and task=='net'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

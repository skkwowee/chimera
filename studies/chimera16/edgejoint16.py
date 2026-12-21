"""Unconditional 51-way first-hit forecasts on all development preplants.

Allow every living opposing pair in both directions plus no firearm hit
before three seconds. Forecast any event, a pair given a hit, then who
deals the hit given the pair. A tie shares unit mass across first edges.
Each stage fits without either team, map or tournament of the test demo.
Score full edges and marginal projections at the same preplant clocks.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import read, sides
from history16 import OUT, development, load_forecasts


def combine(mass, pair, who):
    order = np.arange(25).reshape(5, 5).T.ravel()
    p = pair * mass[:, None]
    out = np.c_[p * who, (p * (1 - who))[:, order], 1 - mass]
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-10)
    np.testing.assert_allclose(sum(sides(out[:, :50])), p, atol=1e-10)
    return out


def reduce(p, task):
    if task == "edge":
        return p
    a, b = sides(p[:, :50])
    if task == "pair":
        return np.c_[a + b, p[:, 50]]
    if task == "side":
        return np.c_[a.sum(1), b.sum(1), p[:, 50]]
    x = p[:, :50].reshape(-1, 2, 5, 5)
    if task == "shooter":
        return np.c_[x.sum(3).reshape(-1, 10), p[:, 50]]
    assert task == "victim"
    return np.c_[x.sum(2)[:, ::-1].reshape(-1, 10), p[:, 50]]


def bank(z):
    r = z["r"]

    def cache(name):
        with np.load(OUT / f"edge{name}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            return dict(f)

    h = cache("hazard")
    pair = cache("pick")
    aim = cache("aim")
    probs = {}
    for name, hazard, match, who in [
        ("full", "side", "side", "side"),
        ("velocity", "velocity", "velocity", "cue"),
        ("axial", "axial", "axial", "cue"),
        ("lag", "lag", "lag", "cue"),
        ("wrong", "wrong", "wrong", "cue"),
        ("gear", "side", "side", "equip"),
        ("peer", "side", "side", "peer"),
        ("clock", "clock", "side", "side"),
        ("identity", "velocity", "side", "side"),
        ("chance", "side", "velocity", "cue"),
        ("flat", "side", "side", None),
    ]:
        q = aim[who] if who else np.full_like(aim["side"], 0.5)
        p = combine(1 - h[hazard][:, 2], pair[match], q)
        assert not (p[:, :50][~z["valid"]] > 0).any()
        probs[name] = p
    return probs, h


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z, t = read()
    r = z["r"]
    truth = np.c_[t["y"], t["first"] > 192]
    pred, h = bank(z)
    np.savez(OUT / "edgejoint-local.npz", r=r, **{k: pred[k] for k in ("full", "velocity", "peer")})
    scopes = dict(
        all=r >= 0, core=r < n, extra=r >= n, quiet=~z["cue"][:, :, 2].any(1), hidden=~z["state"][:, :, 13].any(1)
    )
    rows = []
    for task in ["edge", "pair", "shooter", "victim", "side"]:
        label = reduce(truth, task)
        loss = {k: ((reduce(v, task) - label) ** 2).sum(1) for k, v in pred.items()}
        if task == "side":
            loss["pooled"] = ((h["side"] - label) ** 2).sum(1)
        for scope, m in scopes.items():
            f = d.iloc[r[m]]
            w = np.ones(len(f)) / len(f)
            for ref in loss:
                if ref == "full" or (scope != "all" and ref not in ["velocity", "wrong", "pooled"]):
                    continue
                v = loss[ref][m] - loss["full"][m]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        ref=ref,
                        n=len(f),
                        base=loss[ref][m].mean(),
                        brier=loss["full"][m].mean(),
                        gain=v.mean(),
                        **compare(f, v, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "edgejoint.csv", index=False)
    print(df.query("scope=='all' and ref in ['velocity','pooled']").iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    main()

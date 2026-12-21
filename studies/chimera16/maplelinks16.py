"""Which opponent gives or receives a player's next gun damage?

Include an outside class for no unique event. At equal development
clocks average over eligible living players for a per-player score.
Given is a separate diagnostic, restricting to observed unique events
with two or more candidates. Neither labels nor timing enter held
predictions. Pooled averages the choice model with the network.
For global first damage preserve Birch's time distribution and use
the geometric mean of reciprocal personal assignments to allocate
each time bin. The global and individual questions are distinct.
Positive gains favor model. Fixed predictions, paired series samples.
"""

import numpy as np
import pandas as pd
from birchnet16 import path as birch
from history16 import OUT, development
from islegrid16 import FILE as GRID
from leanwarn16 import bounds
from maplegrid16 import FILE
from maplenet16 import SPLITS, TEST, path
from marshmix16 import norm
from oaknet16 import read
from shoalgrid16 import REV
from shoalscore16 import checks, event, label


def metrics(pred, obs, active, given=False):
    def avg(v):
        return (v * active).sum(1) / active.sum(1).clip(min=1)

    p = pred[..., :10].reshape(len(obs), 10, 2, 5)
    o = np.eye(11)[obs][..., :10].reshape(p.shape)
    if given:
        p = norm(p, (2, 3))
        q = p.sum(2)
        return dict(
            identity=avg(((q - o.sum(2)) ** 2).sum(2)),
            miss=avg(q.argmax(2) != (obs % 5)),
            timing=avg((p[:, :, 0].sum(2) - (obs < 5)) ** 2),
        )
    err = p - o
    outside = err.sum((2, 3)) ** 2
    return dict(
        timed=avg((err**2).sum((2, 3)) + outside),
        actor=avg((err.sum(2) ** 2).sum(2) + outside),
        any=avg(outside),
        early=avg(err[:, :, 0].sum(2) ** 2),
    )


def alerts(rows, frame, s, live, k, role, p, truth):
    # At most one named forecast per round, earliest then strongest.
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    choice = p[..., :10].reshape(-1, 10, 2, 5).sum(2)
    who = choice.argmax(2)
    x = choice.max(2)
    slot = x.argmax(1)
    u = np.arange(len(p))
    score = x[u, slot]
    for threshold in (0.25, 0.5, 0.75):
        sel = np.flatnonzero(score >= threshold)
        if not len(sel):
            continue
        keys = np.lexsort((-score[sel], frame.seconds.to_numpy()[sel], group[sel]))
        sel = sel[keys]
        idx = sel[np.unique(group[sel], return_index=True)[1]]
        a = slot[idx]
        assert live[idx, a].all()
        end = truth[idx, a]
        hit = (end < 10) & (who[idx, a] == end % 5)
        lo, hi = bounds(hit, frame.series.to_numpy()[idx])
        rows.append(
            dict(
                split=s,
                policy="clock",
                scope="alert",
                task=role,
                model=k,
                n=len(idx),
                cut=threshold,
                rate=hit.mean(),
                hits=hit.sum(),
                expected=score[idx].mean(),
                lo=lo,
                hi=hi,
                late=(hit & (end >= 5)).sum(),
            )
        )


def contacts(p):
    x = p[..., :10].reshape(len(p), 10, 2, 2, 5).transpose(0, 2, 3, 1, 4).reshape(len(p), 2, 2, 50)
    sent, received = x[:, 0], x[:, 1]
    return sent, received[:, :, REV]


def run(z, g, d, s, rows):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    frame = d.iloc[r].reset_index(drop=True)
    live = z["live"][use]
    obs = g["label"][use]
    more = g["valid"][use].reshape(len(r), 10, 5).sum(2) > 1
    all_ = r >= 0

    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            return f[key].astype(float)

    controls = [k for k in TEST if k != "pure"] if s == "strict" else []
    bank = {k: get(path(s, k), "edges") for k in ["links", "blank"] + controls}
    for k in ["aim", "full"] + (["wrong", "older", "quiet"] if s == "strict" else []):
        bank["fit_" + k] = get(OUT / f"maplechoice-{s}-{k}-local.npz", "edges")
    bank["pool"] = 0.5 * (bank["links"] + bank["fit_full"])
    tests = [
        ("blank", "links"),
        ("fit_aim", "fit_full"),
        ("fit_full", "links"),
        ("fit_full", "pool"),
        ("links", "pool"),
    ]
    full = (
        tests
        + [(k, "links") for k in controls]
        + [("fit_" + k, "fit_full") for k in ("wrong", "older", "quiet") if s == "strict"]
    )
    grid = g["grid"][use, :, -1].reshape(len(r), 10, 5, 32)
    seen = grid[:, :, :, 8].any(2)
    step = grid[:, :, :, 10].any(2)
    gun = grid[:, :, :, 11].any(2)
    for j, name in enumerate(("target", "source")):
        y = obs[:, :, j]
        scopes = {
            "all": live,
            "given": (y < 10) & more,
            "seen": seen,
            "step_only": step & ~seen & ~gun,
            "gun": gun & ~seen,
        }
        for tag, eligible in scopes.items():
            if s != "strict" and tag not in ("all", "given"):
                continue
            pairs = (
                full if tag in ("all", "given") else tests + [("wrong", "links"), ("lag", "links"), ("quiet", "links")]
            )
            scores = {k: metrics(v[:, :, j], y, eligible, tag == "given") for k, v in bank.items()}
            checks(rows, s, frame, name + "_" + tag, scores, pairs, eligible.any(1), "clock")
        for k in ("pool", "links", "fit_full"):
            alerts(rows, frame, s, live, k, name, bank[k][:, :, j], y)
    with np.load(GRID) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        truth = label(f["pos"][use, 1], (f["delay"][use, 1] >= 64).astype(int), 2)
    ref = 0.5 * sum(get(birch(s, k), "hit260") for k in ("line", "sync"))
    probs = dict(birch=ref)
    for key in ["links", "blank", "fit_full", "fit_aim", "pool"]:
        a, b = contacts(bank[key])
        for part, v in [("send", a), ("receive", b), ("both", np.sqrt(a * b))]:
            q = norm(v, 2) * ref.sum(2, keepdims=True)
            np.testing.assert_allclose(q.sum(2), ref.sum(2), atol=1e-6)
            probs[key + "_" + part] = q
    probs["half"] = 0.5 * (ref + probs["pool_both"])
    probs["quarter"] = 0.75 * ref + 0.25 * probs["pool_both"]
    costs = {k: event(v, truth) for k, v in probs.items()}
    checks(rows, s, frame, "global", costs, [("birch", k) for k in probs if k != "birch"], all_, "clock")
    np.savez(
        OUT / f"maplelinks-{s}-local.npz",
        r=r,
        pool=bank["pool"].astype("f"),
        links=bank["links"].astype("f"),
        before=ref,
        after=probs["pool_both"],
    )
    print(s, flush=True)


if __name__ == "__main__":
    z = read()
    d = development()[0]
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    rows = []
    for s in SPLITS:
        run(z, g, d, s, rows)
    pd.DataFrame(rows).to_csv(OUT / "maplelinks.csv", index=False, float_format="%.10f")

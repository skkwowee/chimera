"""Does the listener-specific contact forecast improve the next gun kill?

Refit personal clean-contact predictions from northview on each set of
outer development training demos. Calculate each quiet player's excess
predicted contact relative to a model that already sees the team pulse
counts. All other players receive zero change. Hold the spectator chance
of a first kill in each interval and by each side fixed. Reallocate mass
among legal pairings by the sum of the two personal excesses. The primary
test affects the late window only and uses a square root likelihood ratio
for each participant, clipping personal probabilities to [.03,.80].

Compare against a nearby ally's pulse history, one second earlier,
both clocks and the first second alone. Forecasts are retrospective
spectator models. A pulse is a potential demo cue, never proof of hearing.
Future events serve as targets only. No reserve or paid compute.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE
from keelnet16 import SPLITS, I, J
from keelpay16 import path as values
from keelpay16 import sample
from larchnet16 import path as reply
from marshmix16 import norm
from northprior16 import forecast
from northscore16 import local
from northview16 import setup
from order16 import weights
from tidetail16 import intervals


def refit(d, z, t, u, x, forms, split, r):
    # Aggregate sufficient statistics by demo. Verify the whole demo is
    # either in or out of each training fold before sharing any block.
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()
    g = groups[z["r"]]
    unique, idx = np.unique(g, return_index=True)
    assert (unique == np.arange(len(unique))).all()
    with np.load(FILE) as f:
        a, b = f[split + "_train"], f[split + "_test"]
        np.testing.assert_array_equal(z["r"][b.any(0)], r)
    np.testing.assert_array_equal(a, a[:, idx][:, g])
    np.testing.assert_array_equal(b, b[:, idx][:, g])
    gid = groups[t["r"]]
    blocks = [np.flatnonzero(gid == tag) for tag in unique]
    gram = np.stack([x[k].T @ x[k] for k in blocks])
    target = np.stack([x[k].T @ u["clean"][k].astype(float) for k in blocks])
    keys = ["total", "actual", "peer", "prior"]
    result = {k: np.zeros(len(x)) for k in keys}
    seen = np.zeros(len(x), int)
    for tr, te in zip(a[:, idx], b[:, idx], strict=True):
        assert not (tr & te).any()
        take = np.flatnonzero(te[gid])
        seen[take] += 1
        bank = gram[tr].sum(0)
        y = target[tr].sum(0)
        for key in keys:
            c = forms[key]
            ridge = np.eye(len(c)) * 20
            ridge[0, 0] = 0.0
            beta = np.linalg.solve(bank[np.ix_(c, c)] + ridge, y[c])
            result[key][take] = (x[np.ix_(take, c)] @ beta).clip(0, 1)
    rows = np.flatnonzero(np.isin(t["r"], r))
    assert seen.max() == 1 and seen.sum() == len(rows) and seen[rows].min() == 1
    if split == "strict":
        with np.load(OUT / "northview-local.npz") as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            np.testing.assert_array_equal(t["j"], f["j"])
            for key in keys:
                np.testing.assert_allclose(result[key], f["risk_" + key], atol=1.0e-6)
    ids = np.searchsorted(r, t["r"][rows])
    np.testing.assert_array_equal(r[ids], t["r"][rows])
    return rows, ids, {k: v[rows] for k, v in result.items()}


def test(d, z, code, t, u, x, forms, split):
    with np.load(local(split)) as f:
        r = f["r"]
        prior = 0.5 * (f["p_blend"] + f["p_timing"])
    with np.load(reply(split, "linked")) as f:
        np.testing.assert_array_equal(r, f["r"])
        response = f["cond"].astype(float)
    with np.load(values(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        pay = f["full"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    n = len(r)
    frame = d.iloc[r]
    ids, row, q = refit(d, z, t, u, x, forms, split, r)
    actor = t["j"][ids]
    mask = np.zeros((n, 10), bool)
    mask[row, actor] = True
    assert mask.sum() == len(ids)
    live = z["valid"][ix].reshape(n, 10, 5).any(2)
    assert not (mask & ~live).any()
    alternate = np.where(mask, rotate(mask), np.arange(10))
    np.testing.assert_array_equal(np.sort(alternate, axis=1), np.broadcast_to(np.arange(10), alternate.shape))
    correction = {}
    for key in ["actual", "peer", "prior"]:
        v = np.zeros((n, 10))
        v[row, actor] = np.log(q[key].clip(0.03, 0.8) / q["total"].clip(0.03, 0.8))
        correction[key] = v
    delta = correction["actual"]
    correction["rotate"] = np.take_along_axis(delta, alternate, axis=1)
    flag = np.zeros_like(mask)
    flag[row, actor] = t["step"][ids]
    group = flag.reshape(n, 2, 5).sum(2)
    count = mask.reshape(n, 2, 5).sum(2)
    mixed = ((group > 0) & (group < count)).any(1)
    true = np.zeros_like(prior)
    first = z["pos"][ix, 0]
    early = z["delay"][ix, 0] < 64
    k = np.flatnonzero(first < 50)
    true[k, (~early[k]).astype(int), first[k]] = 1
    after = true[:, 1]
    timing = prior.reshape(n, 4, 25).sum(2, keepdims=True)
    truth = np.eye(29)[code[ix]]
    scores = {}
    output = []

    def gather(name, p):
        law = forecast(p, response)
        y = frame.win.to_numpy()

        def err(pred, target):
            return np.square(pred - target).reshape(n, -1).sum(1)

        scores[name] = dict(
            edge=err(p, true),
            early=err(p[:, 0], true[:, 0]),
            late=err(p[:, 1], after),
            killer=err(p[:, 1] @ np.eye(10)[I], after @ np.eye(10)[I]),
            victim=err(p[:, 1] @ np.eye(10)[J], after @ np.eye(10)[J]),
            sequence=err(law, truth),
            win=np.square((law * pay).sum(1) - y),
        )

    gather("base", prior)

    def change(name, who, source=0.5, target=0.5, bins=(0.0, 1.0)):
        effect = source * who[:, I] + target * who[:, J]
        p = prior * np.exp(effect[:, None] * np.array(bins)[None, :, None])
        p = (norm(p.reshape(n, 4, 25), 2) * timing).reshape(n, 2, 50)
        np.testing.assert_allclose(p.reshape(n, 4, 25).sum(2, keepdims=True), timing, atol=1.0e-8)
        gather(name, p)

    for name, v in correction.items():
        change(name, v)
    change("shooter", delta, target=0.0)
    change("target", delta, source=0.0)
    change("invert", -delta)
    change("whole", delta, bins=(1.0, 1.0))
    change("now", delta, bins=(1.0, 0.0))
    change("quarter", delta, 0.25, 0.25)
    change("full", delta, 1.0, 1.0)
    comparisons = [("base", k) for k in scores if k != "base"] + [
        (k, "actual") for k in ["prior", "peer", "rotate", "invert"]
    ]
    for scope, m in dict(all=np.ones(n, bool), mixed=mixed).items():
        dsub = frame.iloc[m]
        w = weights(dsub)
        for task in scores["base"]:
            err = {k: v[task][m] for k, v in scores.items()}
            diff = np.stack([err[a] - err[b] for a, b in comparisons], 1)
            stats = intervals(dsub, w, diff)
            for j, (a, b) in enumerate(comparisons):
                output.append(
                    dict(
                        split=split,
                        scope=scope,
                        task=task,
                        n=len(dsub),
                        ref=a,
                        model=b,
                        base=w @ err[a],
                        score=w @ err[b],
                        gain=w @ diff[:, j],
                        series=stats["series_n"][j],
                        up=stats["series_up"][j],
                        low=stats["series_low"][j],
                        high=stats["series_high"][j],
                    )
                )
    for a in ["total", "prior", "peer"]:
        actual = (q["actual"] - u["clean"][ids]) ** 2
        ref = (q[a] - u["clean"][ids]) ** 2
        w = np.ones(len(ids)) / len(ids)
        stats = intervals(frame.iloc[row], w, (ref - actual)[:, None])
        output.append(
            dict(
                split=split,
                scope="all",
                task="personal",
                n=len(ids),
                ref=a,
                model="actual",
                base=w @ ref,
                score=w @ actual,
                gain=w @ (ref - actual),
                series=stats["series_n"][0],
                up=stats["series_up"][0],
                low=stats["series_low"][0],
                high=stats["series_high"][0],
            )
        )
    return output


if __name__ == "__main__":
    d, h = development()[:2]
    t, u, x, forms = setup(d, h)
    z, code, _ = sample(d)
    report = pd.DataFrame([row for split in SPLITS for row in test(d, z, code, t, u, x / 2, forms, split)])
    report.to_csv(OUT / "northcue.csv", index=False, float_format="%.10f")
    print(
        report.query("scope=='all' and model=='actual' and task in ('personal','late')").round(8).to_string(index=False)
    )

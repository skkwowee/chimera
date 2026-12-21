"""Joint forecasts over gun-kill time, both names and round winner.

Compare the direct five-second pair and hazard to integrating all four
predicted windows. Leave the prior conditional response to each named
death fixed. The time-specific rows give the probability that the first
opposing gun kill falls in that window and has the predicted names.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgejoint16 import combine, reduce
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from pressmatch16 import compare as value
from scipy.special import expit, logit
from volleyfirst16 import folds
from volleygrid16 import read


def bank(r, split):
    def load(name):
        with np.load(OUT / f"{name}-{split}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            return dict(f)

    base = load("reticledir")
    old = base["full"]
    tim = load("triggertime")
    pair = load("triggerrank")
    direction = load("triggeraim")["bytime"]
    a, b = sides(old[:, :50])
    who = a / (a + b).clip(min=1e-60)
    first = (a + b) / ((a + b).sum(1, keepdims=True))
    m = tim["direct"]
    p = pair["flat"]
    z = tim["full"]
    h = pair["bytime"]

    def joint(q, v, k):
        return combine(z[:, k], q, v)[:, :50]

    def total(u):
        return np.c_[u, 1 - u.sum(1)]

    time = np.stack([joint(h[:, k], direction[:, k], k) for k in range(4)], axis=1)
    aligned = np.stack([joint(h[:, k], who, k) for k in range(4)], axis=1)
    base5 = combine(m, p, who)
    probs = dict(
        old=old,
        incidence=combine(m, first, who),
        ranking=combine(1 - old[:, 50], p, who),
        pooled=base5,
        delay=combine(1 - z[:, 4], p, who),
        rank_time=total(aligned.sum(1)),
        timed=total(time.sum(1)),
    )
    np.testing.assert_allclose(probs["timed"][:, 50], z[:, 4], atol=1e-10)
    for q in probs.values():
        assert q.min() >= -1e-10 and not q[old == 0].any()
        np.testing.assert_allclose(q.sum(1), 1)
    # Matched delayed forecast retains exactly the same first-death mass
    # after one second, but uses the pooled choice of names.
    late = total(time[:, 2:].sum(1))
    early = total(time[:, :2].sum(1))

    def neutral(mass):
        return combine(mass, p, who)

    signals = dict(
        all=probs,
        late=dict(timed=late, pooled=neutral(z[:, 2:4].sum(1))),
        early=dict(timed=early, pooled=neutral(z[:, :2].sum(1))),
    )
    prior = load("reticlevalue")
    effect = prior["effect"]
    pred = {k: (v * effect).sum(1) for k, v in probs.items()}
    np.testing.assert_allclose(pred["old"], prior["full"], atol=1e-10, rtol=0)
    pred.update({k: prior[k] for k in ("state", "direct", "support", "wider")})
    np.savez(
        OUT / f"triggerjoint-{split}-local.npz",
        r=r,
        old=old,
        pooled=base5,
        timed=probs["timed"],
        time=time,
        win=pred["timed"],
        pooled_win=pred["pooled"],
    )
    return signals, pred


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    y = d.win.to_numpy()[r]
    truth = np.c_[t["edge"], t["k"] < 0]
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        use, _ = folds(d, r, len(dev), split)
        frame = d.iloc[r[use]]
        w = np.ones(len(frame)) / len(frame)
        signals, pred = bank(r[use], split)
        pairs = [("pooled", q) for q in ("old", "incidence", "ranking")] + [
            ("timed", q) for q in ("old", "pooled", "delay", "rank_time")
        ]
        for window, prob in signals.items():
            actual = truth[use].copy()
            if window != "all":
                mask = (t["lead"][use] >= 64) == (window == "early")
                actual[mask, :50] = 0
                actual[mask, 50] = 1
            for task in ["pair", "edge", "shooter", "victim", "side"]:
                loss = {k: ((reduce(q, task) - reduce(actual, task)) ** 2).sum(1) for k, q in prob.items()}
                for k, ref in pairs if window == "all" else [("timed", "pooled")]:
                    gain = loss[ref] - loss[k]
                    rows.append(
                        dict(
                            task=task,
                            pool=window,
                            split=split,
                            model=k,
                            ref=ref,
                            n=len(frame),
                            base=w @ loss[ref],
                            brier=w @ loss[k],
                            gain=w @ gain,
                            **compare(frame, gain, w),
                        )
                    )
        contrasts = pairs + [(a, b) for a in ("pooled", "timed") for b in ("state", "direct", "support", "wider")]
        for k, ref in contrasts:
            rows.append(
                dict(
                    task="win",
                    pool="pre",
                    split=split,
                    model=k,
                    ref=ref,
                    **value(frame, y[use], pred[ref], pred[k], weights(frame)),
                )
            )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
            variants = dict(state=p)
            idx = r[use]
            ok = (p[idx] > 0) & (p[idx] < 1)
            for k, q in pred.items():
                if k == "state":
                    continue
                copy = p.copy()
                copy[idx[ok]] = expit(logit(p[idx[ok]]) + 0.5 * (logit(q[ok]) - logit(pred["state"][ok])))
                variants[k] = copy
            for row in report(dev, split, variants, contrasts):
                rows.append(dict(task="win", pool="core", **row))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "triggerjoint.csv", index=False)
    print(df.query("split=='strict' and ref=='old'").iloc[:, :9].round(7).to_string(index=False))


if __name__ == "__main__":
    main()

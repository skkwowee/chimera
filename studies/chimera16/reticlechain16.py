"""Does modeling weapon fire and damage separately help forecast kill direction?

For each possible first kill pair, marginalize who fires first and who
inflicts first firearm damage within the pair. A shot can concern an
unrelated fight. The no-unique-first cases are excluded from the
corresponding binary fit and treated as neutral in subsequent fits.
The death direction is always scored on the same eligible sample.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgejoint16 import reduce
from history16 import OUT, development, load_forecasts
from reticleboard16 import load
from reticledir16 import EXTRA, SUPPORT, joint, mat
from reticleevent16 import data
from scipy.special import expit
from volleyfirst16 import folds
from volleygrid16 import read


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = load()
    t = data()
    r = t["r"]
    x = mat(z, SUPPORT + EXTRA)
    del z
    idx = np.flatnonzero(t["known"])
    seen = x[idx, t["pair"][idx]].astype(float)
    labels = {k: t[k][idx] for k in ("fire", "hit", "kill")}
    bank = {key: np.zeros(x.shape[:2]) for key in ["fire", "hit", "kill", "after_fire", "after_hit", "chain"]}
    for step, (a, b) in enumerate(folds(d, r, n, "strict")[1]):
        forecast = x[b]

        def model(key, given=None, a=a, forecast=forecast):
            keep = a[idx] & (labels[key] != 0.5)
            train = seen[keep]
            if given:
                train = np.c_[train, 4 * labels[given][keep] - 2]
            m = fitlog(train, labels[key][keep], 0.15)
            score = forecast @ m.coef_[0, : x.shape[2]] + m.intercept_[0]
            if given:
                alpha = 2 * m.coef_[0, -1]
                return expit(score - alpha), expit(score + alpha)
            return expit(score)

        fire, hit, kill = [model(k) for k in labels]
        first_ct, first_t = model("hit", "fire")
        hit_ct, hit_t = model("kill", "hit")
        after_fire = first_ct + (first_t - first_ct) * fire
        for key, v in dict(
            fire=fire,
            hit=hit,
            kill=kill,
            after_fire=after_fire,
            after_hit=hit_ct + (hit_t - hit_ct) * hit,
            chain=hit_ct + (hit_t - hit_ct) * after_fire,
        ).items():
            bank[key][b] = v
        if step % 25 == 0:
            print(step, flush=True)
    np.savez(OUT / "reticlechain-local.npz", r=r, **bank)
    with np.load(OUT / "reticledir-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        baseline = f["full"]
    np.testing.assert_allclose(joint(baseline, bank["kill"]), baseline, atol=1e-10)
    rows = []
    for task, key, ref in [
        ("fire", "fire", "hit"),
        ("hit", "after_fire", "hit"),
        ("kill", "after_hit", "kill"),
        ("kill", "chain", "kill"),
        ("kill", "hit", "kill"),
    ]:
        for scope, m in dict(
            all=t["known"], fast=t["known"] & (t["lead"] <= 32), late=t["known"] & (t["lead"] >= 64)
        ).items():
            keep = m & (t[task] != 0.5)
            frame = d.iloc[r[keep]]
            w = np.ones(len(frame)) / len(frame)
            y = t[task][keep]
            new, old = [(bank[name][keep, t["pair"][keep]] - y) ** 2 for name in [key, ref]]
            rows.append(
                dict(
                    scope=scope,
                    task=task,
                    model=key,
                    ref=ref,
                    n=len(frame),
                    base=w @ old,
                    brier=w @ new,
                    gain=w @ (old - new),
                    **compare(frame, old - new, w),
                )
            )
    grid = read()
    truth = np.c_[grid["edge"], grid["k"] < 0]
    for task in ["side", "edge"]:
        for key in ("chain", "after_hit"):
            frame = d.iloc[r]
            w = np.ones(len(frame)) / len(frame)
            new, old = [
                ((reduce(p, task) - reduce(truth, task)) ** 2).sum(1) for p in [joint(baseline, bank[key]), baseline]
            ]
            rows.append(
                dict(
                    scope="all",
                    task=task,
                    model=key,
                    ref="kill",
                    n=len(frame),
                    base=w @ old,
                    brier=w @ new,
                    gain=w @ (old - new),
                    **compare(frame, old - new, w),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reticlechain.csv", index=False)
    print(df.query("scope=='all'").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

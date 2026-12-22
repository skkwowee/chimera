"""Citrine. Score quiet joint predictions and the first team call.

Primary is six-state summed Brier on a clean one-second warning.
First calls are the earliest threshold per round and side. Use one
top role, break ties by slot. Lead to the first estimated screen is
summarized only over correct calls. A hit may have a prior shot unless
Clean is required. Count distinct surviving actors and trades by slot.
Series resampling is paired with probabilities fixed.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinelate16 import MAIN, TEST, path
from citrinescore16 import OUT, SPLITS, bootstrap, correct, development, load, read, tasks

RULES = [("screen", 0.35), ("survive", 0.15), ("death", 0.10), ("clean", 0.04), ("clean_safe", 0.015)]


def extract(p):
    q = p[:, :272].reshape(len(p), 136, 2)[:, :, 1] if p.shape[1] == 273 else p[:, :136]
    v = q[:, :135].reshape(len(p), 5, 3, 3, 3)[:, :, 2]
    return dict(clean=v.sum((2, 3)), clean_safe=v[:, :, 2, 0], clean_shot=v[:, :, 1:].sum((2, 3)))


def targets(z):
    p = correct(z)
    clean = p["screen"] * z["target_late"][:, None]
    p.update(clean=clean, clean_safe=clean * p["survive"], clean_shot=clean * p["shoot"])
    return p


def outputs(z):
    p = tasks(read(z, "strict", "chain"))
    p.update(extract(read(z, "strict", "joint", path)))
    ref = tasks(read(z, "strict", "motion"))
    ref.update(extract(read(z, "strict", "motion", path)))
    return p, ref


def select(z, q, cut):
    return first(z["r"] * 2 + z["side"], z["tick"], q.max(1), q.max(1) >= cut)


def main():
    z = load()
    d = development()[0]
    y = targets(z)
    rows = []
    stat = bootstrap(d, z["r"])
    for s in SPLITS:
        pool = {}
        for key in MAIN + (TEST if s == "strict" else ()):
            pred = extract(read(z, s, key, path))
            for k, v in pred.items():
                delta = v - y[k]
                score = (delta**2).sum(1) + delta.sum(1) ** 2
                if key == "joint":
                    pool[k] = score
                    continue
                rows.append(
                    dict(
                        split=s,
                        test="paired",
                        task=k,
                        ref=key,
                        n=len(score),
                        base=score.mean(),
                        score=pool[k].mean(),
                        **stat(score - pool[k]),
                    )
                )
    p, ref = outputs(z)
    for k, cut in RULES:
        a = p[k].argmax(1)
        for c in (cut, cut * 1.5, cut * 2):
            ix = select(z, p[k], c)
            if len(ix) < 15:
                continue
            hit = y[k][ix, a[ix]].astype(bool)
            good = ix[hit]
            prob = p[k][ix, a[ix]]
            known = z["name"][ix] % 5 == a[ix]
            rows.append(
                dict(
                    split="strict",
                    test="first",
                    task=k,
                    cut=c,
                    n=len(ix),
                    eligible=len(np.unique(2 * z["r"] + z["side"])),
                    hits=len(good),
                    miss=len(ix) - len(good),
                    pred=prob.mean(),
                    obs=hit.mean(),
                    earlier=(z["pre"][good] < 999).sum(),
                    screen=(known & z["event"][ix]).sum(),
                    lead=np.median(z["lag"][good]) / 64 if len(good) else None,
                    quiet=z["target_late"][good].sum(),
                    safe=z["target_survive"][good].sum(),
                    trades=y["trade"][good, a[good]].sum(),
                    **bootstrap(d, z["r"][ix])(hit - prob),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "citrinewarning.csv", index=False, float_format="%.9f")
    print(out.query("split=='strict' and task=='clean'").to_string(index=False))


if __name__ == "__main__":
    main()

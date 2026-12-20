"""Hold directed pair features fixed while changing training examples or labels.
Proxy victims are the most aligned nearby enemy at forecast time, never observed
targets. Compare to adding motion and threat context with original labels.
"""

import numpy as np
import pandas as pd
from gapname16 import dataset
from history16 import OUT, folds
from impactoccur16 import fit


def main():
    d, h, r, shot, target, actor, victim, e, i, j, aim, near, features, label = dataset()
    first = shot.min(1)
    unique = (first <= 192) & ((shot == first[:, None]).sum(1) == 1)
    assert (unique[target]).all()
    base = features["state"]
    active = np.zeros_like(aim, dtype=bool)
    active[e, i, j] = True
    aligned = aim * near * active
    proxy = (i == actor[e]) & (j == aligned.argmax(2)[e, i])
    assert np.all(np.bincount(e[proxy], minlength=len(r))[unique] == 1)
    combined = np.where(target[e], label, proxy)
    # Exclude the proposed opponent when summarizing other threats.
    incoming = aligned.transpose(0, 2, 1)

    def other(a, b):
        return np.where(np.arange(10) != b[:, None], incoming[e, a], 0).max(1)

    threat = np.c_[other(i, j), other(j, i), aligned[e, i, j] * aligned[e, j, i]]
    v = np.diff(h[r, -3:, :, :2], axis=1)
    speed = np.linalg.norm(v, axis=3)

    def motion(a):
        past, now = speed[e, :, a].T
        brake = np.maximum(past - now, 0)
        turn = (v[e, 0, a] * v[e, 1, a]).sum(1) / (past * now).clip(min=1)
        return np.c_[past, brake, turn, (past >= 80) & (now < 80), now >= 80]

    move = np.c_[motion(i), motion(j)]
    strategies = dict(
        original=(target, label, base),
        proxy=(target, proxy, base),
        all_proxy=(unique, proxy, base),
        mixed=(unique, combined, base),
        later=(unique & (first >= 32), combined, base),
        braking=(target, label, np.c_[base, move]),
        threat=(target, label, np.c_[base, threat]),
        both=(target, label, np.c_[base, move, threat]),
    )
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        calls = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[calls], z["r"])
        need = np.isin(e, calls)
        pred = {key: np.full(len(e), np.nan) for key in strategies}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            b = need & np.isin(r, te)[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[e[b]]])
            for key, (include, y, x) in strategies.items():
                a = (train & include)[e]
                assert np.isnan(pred[key][b]).all()
                pred[key][b] = fit(x, y, a, b)
        picks = {}
        for key, p in pred.items():
            assert np.isfinite(p[need]).all()
            order = np.lexsort((-aim[e, i, j], -p, e))
            picks[key] = order[np.r_[0, np.cumsum(np.bincount(e))[:-1]]][calls]
        q = picks["original"]
        np.testing.assert_array_equal(np.c_[i[q], j[q]], z["state"])
        group = pd.factorize(d.series.iloc[r[calls]])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for task, truth in dict(shooter=unique[e] & (i == actor[e]), pair=target[e] & label).items():
            for key, idx in picks.items():
                correct = truth[idx]
                diff = correct.astype(int) - truth[q]
                boot = w @ np.bincount(group, diff) / (w @ np.bincount(group))
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=key,
                        calls=len(idx),
                        correct=correct.sum(),
                        timely=(correct & (first[calls] >= 32)).sum(),
                        precision=correct.mean(),
                        lead=np.median(first[calls[correct]]) / 64,
                        added=(diff > 0).sum(),
                        lost=(diff < 0).sum(),
                        gain=diff.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapsupervise.csv", index=False)
    print(df.pivot(index="model", columns=["task", "split"], values="correct").to_string())


if __name__ == "__main__":
    main()

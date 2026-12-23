"""Hold involvement and fold-specific tie risk fixed across all identity
models. Compare the five-way choice, seven-way forecast and named alerts."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitefrontten16 import FILE as TEN
from crocoiteroutenet16 import FILE, development, g, sample


def tie_rate(tr, te, s, target, valid):
    tie = np.zeros(len(s))
    multiple = valid.sum(1) > 1
    for train, test in zip(tr[:, s], te[:, s], strict=True):
        sample = train & multiple & (target != 5)
        tie[test & multiple] = ((target[sample] == 6).sum() + 1) / (sample.sum() + 2)
    return tie


def loss(a, y):
    prob = a[np.arange(len(y)), y]
    return np.c_[((a - np.eye(a.shape[1])[y]) ** 2).sum(1), -np.log(prob.clip(1e-10)), a.argmax(1) != y]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(TEN) as b:
        s, q, w, valid, target, key, outside, screened, lag, dist, angle, o = [
            f[k]
            for k in (
                "s",
                "q",
                "w",
                "valid",
                "target",
                "key",
                "outside",
                "screened",
                "first",
                "distance",
                "angle",
                "opponent",
            )
        ]
        for k in ("s", "q", "w"):
            np.testing.assert_array_equal(f[k], b[k])
        s = s[q]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        hidden = outside & screened
        named = dict(all=w >= 0, duel=~outside, others=outside, hidden=hidden, choice=hidden & (valid.sum(1) > 1))
        plan = units(dict(r=ids), r, named)
        conditional = units(dict(r=ids), r, {k: m & (target < 5) for k, m in named.items()})
        idx = np.arange(len(s))
        uniform = valid / valid.sum(1, keepdims=True)

        def simple(k):
            return 0.95 * np.eye(5)[k] + 0.05 * uniform

        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            bank.update(
                nearest=simple(np.where(valid, dist, np.inf).argmin(1)),
                aim=simple(np.where(valid, angle, np.inf).argmin(1)),
                original=simple(key % 5),
                uniform=uniform,
            )
            hit = b[split + "_full"][:, 8].astype(float)
            tie = tie_rate(tr, te, s, target, valid)
            mult = {}
            choice = {}
            for mode, prob in bank.items():
                pred = np.c_[prob * (hit * (1 - tie))[:, None], 1 - hit, hit * tie]
                np.testing.assert_allclose(pred.sum(1), 1, atol=1e-5)
                assert not prob[~valid].any()
                mult[mode] = loss(pred, target)
                choice[mode] = loss(prob, target.clip(max=4))
                if mode not in ("full", "none", "nearest", "original"):
                    continue
                pick = prob.argmax(1)
                joint = pred[idx, pick]
                for scope in ("hidden", "choice"):
                    for gate, values in (("fixed", hit), ("joint", joint)):
                        for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                            j = first(z, s, 32, w, values, named[scope], cut)
                            if not len(j):
                                continue
                            yes = j[pick[j] == target[j]]
                            rows.append(
                                dict(
                                    panel=gate,
                                    design=mode,
                                    scope=scope,
                                    split=split,
                                    cut=cut,
                                    n=len(j),
                                    possible=len(plan[scope][0]),
                                    forecast=joint[j].mean(),
                                    correct=len(yes),
                                    unique=(target[j] < 5).sum(),
                                    ties=(target[j] == 6).sum(),
                                    quiet=(target[j] == 5).sum(),
                                    lead=np.median(lag[yes]) if len(yes) else np.nan,
                                )
                            )
                            if (
                                mode == "full"
                                and gate == "joint"
                                and scope == "hidden"
                                and split == "strict"
                                and cut == 0.5
                            ):
                                for group in (yes, j[(target[j] < 5) & (pick[j] != target[j])], j[target[j] == 5]):
                                    for u in group[:2]:
                                        print(
                                            d.iloc[z["r"][s[u]]][["demo", "round"]].tolist(),
                                            z["t"][s[u]] + 32,
                                            w[u],
                                            o[u, pick[u]],
                                            key[u],
                                            joint[u],
                                            lag[u],
                                            o[u, target[u]] if target[u] < 5 else -1,
                                        )
            for panel, values, group in (("forecast", mult, plan), ("identity", choice, conditional)):
                score(rows, d, group, split, panel, values, ["brier", "log", "error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteroutescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

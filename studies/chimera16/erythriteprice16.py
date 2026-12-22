"""Erythrite. What is the value of a 1-for-1?
Compare the net margin with exact projected survivors on both sides.
Use the same pre-shot features throughout. Train on observed casualty
counts only in the training folds. At held readings integrate over
the 36 possible outcomes. Empty teams can still win. Equal losses
are not necessarily trades. Keep early round ends and every miss.
"""

import numpy as np
import pandas as pd
from erythritenet16 import FILE, targets
from seranditescore16 import development, g, m, read, scopes


def roster(z):
    us, hp, _, them, ohp, _ = z["core"][:, 4:].T
    core = np.c_[z["core"], z["margin"], np.log(us / them), np.sqrt(hp) - np.sqrt(ohp)]
    dead = targets(z)[-1]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    a = (dead & ally).sum(1)
    b = (dead & ~ally).sum(1)
    return core, us, them, a, b


def law(v, z):
    p = v.reshape(-1, 6, 6).astype(float)
    ct = z["u"] >= 5
    p[ct] = p[ct].transpose(0, 2, 1)
    return p.reshape(-1, 36)


def changes(us, them, a, b):
    # Net, relative lead change, log ratio change, elimination, losses.
    def lead(x, y):
        return (x - y) / (x + y).clip(min=1)

    def strength(x, y):
        return np.log((x + 0.5) / (y + 0.5))

    us, them, a, b = np.broadcast_arrays(us, them, a, b)
    left = (us - a).clip(min=0)
    right = (them - b).clip(min=0)
    return np.stack(
        [
            b - a,
            lead(left, right) - lead(us, them),
            strength(left, right) - strength(us, them),
            (right == 0).astype(float) - (left == 0),
            a + b,
        ],
        -1,
    )


def fit(z, cv, core, actual, possible, cols):
    out = np.empty(possible.shape[:2])
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        b = m.logistic(np.c_[x, 4 * actual[tr][:, cols]], z["win"][tr].astype(float), penalty=120)
        n = x.shape[1]
        h = st(core[te]) @ b[:n]
        out[te] = m.expit(h[:, None] + 4 * (possible[te][:, :, cols] @ b[n:]))
    return out


def prices(z, cv, core, us, them, a, b):
    i, j = np.indices((6, 6)).reshape(2, -1)
    obs = changes(us, them, a, b)
    hypo = changes(us[:, None], them[:, None], i, j)
    np.testing.assert_allclose(hypo[np.arange(len(a)), 6 * a + b], obs)
    for name, cols in [("net", [0]), ("lead", [1]), ("log", [2]), ("joint", [0, 2, 3, 4])]:
        yield name, fit(z, cv, core, obs, hypo, cols)


def groups(z, us, them):
    return dict(scopes(z), small=np.flatnonzero(us + them <= 5), large=np.flatnonzero(us + them > 5))


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, a, b = roster(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {}
        for name, cost in prices(z, cv, core, us, them, a, b):
            for tag in ("split", "branch"):
                mass = law(arms[split + "_" + tag], z)
                pred[tag + name] = (mass * cost).sum(1)
        scores = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        for scope, i in groups(z, us, them).items():
            for first, second in [
                ("splitnet", "splitlead"),
                ("splitnet", "splitlog"),
                ("splitnet", "splitjoint"),
                ("splitnet", "branchnet"),
                ("splitjoint", "branchjoint"),
                ("branchnet", "branchjoint"),
            ]:
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    first + "_vs_" + second,
                    ["win"],
                    scores[first][i],
                    scores[second][i],
                )
        print(split, {k: v.mean().round(7) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "erythriteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

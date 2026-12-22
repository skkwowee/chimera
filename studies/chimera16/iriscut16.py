"""Iris. Does dependence between the two most engaged opponents
matter for valuing a round? Average out those two outcomes within
EACH fixed configuration of all other deaths. This preserves the
entire nine-player distribution for every subset omitting either one.
In particular the marginal loss-count law on each team is unchanged.
Compare to breaking every link, or breaking just one other pair.
Contrasts are about predicted probabilities only. They do not show
the effect of changing a move. Development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gentianprice16 import law
from heatherscore16 import (
    CODE,
    OUT,
    SPLITS,
    STATES,
    WEIGHTS,
    bootstrap,
    brier,
    count_law,
    development,
    first,
    load,
    truth,
)
from irispair16 import pick, support
from irisscore16 import read


def sever(dist, a, c):
    # Group the column indices by the states of the other eight.
    mass = np.empty_like(dist)
    ids = np.arange(1024)
    assert ((a < 5) & (c >= 5)).all()
    for x, y in set(zip(a, c, strict=True)):
        k = np.flatnonzero((a == x) & (c == y))
        left, right = WEIGHTS[x], WEIGHTS[y]
        other = ids[(ids & (left + right)) == 0]
        cols = other[:, None, None] + np.array([[0, right], [left, left + right]])
        block = dist[k[:, None, None, None], cols]
        u = block.sum(2, keepdims=True)
        v = block.sum(3, keepdims=True)
        total = block.sum((2, 3), keepdims=True)
        new = u * (v / np.where(total > 0, total, 1))
        np.testing.assert_allclose(new.sum(2, keepdims=True), u, atol=1.0e-13)
        np.testing.assert_allclose(new.sum(3, keepdims=True), v, atol=1.0e-13)
        mass[k[:, None, None, None], cols] = new
    np.testing.assert_allclose(mass @ STATES, dist @ STATES, atol=1.0e-13)
    np.testing.assert_allclose(mass.sum(1), 1)
    return mass


def loss(dist, hit, access, win, price):
    c = count_law(dist)
    prob = (access + (price * c).sum(1)) * 0.5
    scores = dict(full=brier(dist, hit), counts=brier(c, CODE[hit]), win=(prob - win) ** 2)
    return scores, prob, c.reshape(-1, 6, 6)


def main():
    z, v = load()
    d = development()[0]
    t = truth(z, v)
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "cross")
        dist = p["dist"]
        b = np.arange(len(i))
        r = z["r"][i]
        a, c, strength = pick(z, s, i)
        alt = rotate(z["live"][i])
        direct, cover, _, _ = support(z, i, a, c)
        with np.load(OUT / f"heatherprice-{s}-local.npz") as f:
            np.testing.assert_array_equal(i, f["idx"])
            args = t["code"][i], f["access"], d.win.to_numpy(float)[r], f["surface"]
        games = z["live"][i].reshape(-1, 2, 5).sum(2).min(1) > 1
        groups = dict(
            all=b,
            many=b[games],
            first=b[first(r, z["tick"][i], -i)],
            committed=b[strength >= 0.5],
            third=b[cover.any(1)],
            sight=b[direct],
        )
        stats = {k: bootstrap(d, r[q]) for k, q in groups.items()}
        held, prob, law0 = loss(dist, *args)
        for key in ("pair", "other", "all"):
            if key == "all":
                cut = law((dist @ STATES).clip(0, 1))
            elif key == "pair":
                cut = sever(dist, a, c)
            else:
                cut = sever(dist, alt[b, a], alt[b, c])
            ref, price, law1 = loss(cut, *args)
            if key != "all":
                for dim in (1, 2):
                    np.testing.assert_allclose(law0.sum(dim), law1.sum(dim), atol=1.0e-13)
            delta = np.abs(price - prob)
            for k, q in groups.items():
                for label, score in held.items():
                    base = ref[label]
                    rows.append(
                        dict(
                            split=s,
                            scope=k,
                            cut=key,
                            task=label,
                            n=len(q),
                            base=base[q].mean(),
                            score=score[q].mean(),
                            **stats[k](base[q] - score[q]),
                            mean_move=delta[q].mean(),
                            max_move=delta[q].max(),
                            point=int((delta[q] >= 0.01).sum()),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "iriscut.csv", index=False, float_format="%.10f")
    print(out.query('split=="strict" and scope=="all"').to_string(index=False))


if __name__ == "__main__":
    main()

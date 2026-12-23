"""Update odds using realized changes and a rolling estimate of
remaining half-second combat. Hold formulas fixed outside all folds."""

import numpy as np
import pandas as pd
from crocoitephenakiteroll16 import FILE as ROLL
from crocoitephenakitescore16 import NET, OUT, PRICE, STATE, development, expectation, odds, sample, score, units
from scipy.special import expit


def change(r, hp, p):
    q, j, u = r["q"], r["j"], r["u"]
    sign = np.where(u < 5, -1.0, 1.0)

    def pack(v):
        return np.bincount(4 * q + j, weights=sign * v, minlength=4 * len(hp)).reshape(len(hp), 4)

    return pack(p[:, 0] * hp[q, j, u] / 100), pack(p[:, 1])


def designs(a, b, n, r, split):
    key = split + "_"
    base = odds(b[key + "combat"])[:, None]
    hp = a["hp"]
    delta = a["effects"][:, :, 0]
    count = a["effects"][:, :, 1]
    original = expectation(n, n[key + "full"])
    initial = original[:, 1:] - original[:, :-1]
    realized = delta[:, :-1]
    alive = count[:, :-1]
    rates = dict(hp=realized, live=alive, prior=realized * 0, mix=0.5 * (realized + alive))
    for mode in ("full", "mute", "silent", "wrong", "stale", "still", "reverse", "solo", "direct"):
        damage, death = change(r, hp, r[key + mode])
        correction = damage[:, 1:] - initial
        rates[mode] = realized + correction
        if mode == "full":
            rates.update(
                next=realized + damage[:, 1:],
                flat=realized + damage[:, 1:] - damage[:, :1],
                half=realized + 0.5 * correction,
                reverse_update=realized - correction,
                death=realized + death[:, 1:],
                mixed=0.5 * (realized + alive + correction + death[:, 1:] - death[:, :1]),
            )
    return {k: expit(base + v) for k, v in rates.items()}


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(STATE) as a, np.load(PRICE) as b, np.load(NET) as n, np.load(ROLL) as r:
        s = a["s"]
        for item in (b, n, r):
            np.testing.assert_array_equal(s, item["s"])
        hp = a["hp"]
        q, j = np.where(a["ok"][:, 1:])
        actual, _ = change(r, hp, r["y"])
        delta = a["effects"][:, :, 0]
        np.testing.assert_allclose(actual[q, j + 1], delta[q, j + 1] - delta[q, j], atol=1e-6)
        y = a["y"][q]
        groups = units(
            dict(r=z["r"][s]),
            q,
            dict(all=q >= 0, changed=(hp[q, j + 1] != hp[q, 0]).any(1), quiet=(hp[q, j + 1] == hp[q, 0]).all(1)),
        )
        for split in ("strict", "teams", "maps"):
            pp = designs(a, b, n, r, split)
            costs = {k: (p[q, j] - y)[:, None] ** 2 for k, p in pp.items()}
            for ref in ("hp", "full"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakiteflow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

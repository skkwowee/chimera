"""Earliest projected threat per opening, with overlap weighting by
coarse pre-decision strata and whole-series bootstrap."""

import numpy as np
import pandas as pd
from crocoiteeuclasepeelresponse16 import development, sample, targets
from crocoiteeuclasepeeltiming16 import OUT, PAIRS, flags, limited


def contrasts(rows, series, tag, mask, exposed, match, y, names):
    ix = np.flatnonzero(mask)
    group = exposed[ix].astype(int)
    _, pairs = np.unique(match[ix], return_inverse=True)
    _, codes = np.unique(series[ix], return_inverse=True)
    rng = np.random.default_rng(813)
    n = codes.max() + 1
    boot = rng.multinomial(n, np.full(n, 1 / n), size=1500)
    w = np.vstack([np.ones(n), boot])[:, codes]
    all_mass = np.zeros(len(w))
    total = np.zeros((len(w), 2, len(names)))
    cases = np.zeros(2, int)
    for k in np.unique(pairs):
        arms = [(group == a) & (pairs == k) for a in (0, 1)]
        if not all(m.any() for m in arms):
            continue
        size = np.stack([w[:, m].sum(1) for m in arms], 1)
        mass = size.prod(1) / size.sum(1).clip(1)
        all_mass += mass
        for j, m in enumerate(arms):
            cases[j] += m.sum()
            total[:, j] += mass[:, None] * (w[:, m] @ y[ix[m]]) / size[:, j, None].clip(1)
    if not all_mass[0]:
        return
    ok = all_mass > 0
    value = total[ok] / all_mass[ok, None, None]
    dif = value[:, 1] - value[:, 0]
    for i, name in enumerate(names):
        lo, hi = np.percentile(dif[1:, i], [2.5, 97.5])
        rows.append(
            dict(
                scope=tag,
                endpoint=name,
                covered=cases[1],
                control=cases[0],
                series=n,
                draws=ok.sum() - 1,
                one=value[0, 1, i],
                two=value[0, 0, i],
                difference=dif[0, i],
                series_low=lo,
                series_high=hi,
            )
        )


def main():
    rows = []
    d = development()[0]
    z = sample()
    with np.load(PAIRS) as a:
        q, j = a["q"], a["j"]
        series = d.series.to_numpy()[z["r"][a["s"][q]]]
        cover = flags(a)["armed"]
        lock = limited(a)
        active = a["incoming"][:, 0] > 0
        enemy = a["loaded_enemy"] & (a["wait_enemy"] <= 8)
        first = np.argmax(a["incoming"], 1)
        rank = a["incoming_focus"].max(1)
        near = rank >= np.exp(-15 / 12)
        match = active.astype(int) + 2 * near + 4 * enemy + 8 * (a["returning"].any(1))
        y = targets(a).sum(1)
        dt = a["hit_ally"].min(1)
        helper = (dt <= 64) & (dt < a["hit_enemy"])
        outcome = np.c_[a["actor_y"][:, 1:3], a["kill_enemy"] <= 64, helper, y[:, 0], y[:, 5], rank, active, enemy]
        names = ["dead", "loss", "killed_by_rival", "help_first", "help", "trade", "focus", "current", "ready_rival"]
        for scope, sel in (("limited", lock), ("free", ~lock)):
            order = np.lexsort((a["rival"], a["actor"], -rank, first, j, q))
            order = order[sel[order]]
            chosen = order[np.unique(q[order], return_index=True)[1]]
            m = np.zeros(len(q), bool)
            m[chosen] = True
            for name, code in (("raw", np.zeros(len(q), int)), ("matched", match)):
                contrasts(rows, series, scope + "_" + name, m, cover, code, outcome, names)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeelcontrast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

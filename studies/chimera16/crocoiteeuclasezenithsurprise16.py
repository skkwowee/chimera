"""Test fold-held exposure innovations against stale geometry and wrong-partner controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G
from crocoiteeuclasexylemscore16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    units,
    variants,
    wake,
)
from crocoiteeuclasezenithnet16 import store
from scipy.special import expit, logit


def side(y, row, col, n):
    return np.bincount(row, weights=y * np.where(G[col] < 5, 1, -1), minlength=n)


def signals(f, split, n):
    row, col = f["row"], f["col"]
    actual = f["y"]
    previous = f["carry"]
    expected = f[split + "_cue"].astype(float)
    wrong = f["wrong"]
    for tag, p in dict(level=0, carry=previous, expected=expected, travel=f[split + "_travel"]).items():
        q = actual - p
        for name, k in (("aim", 1), ("trade", 4), ("free", 5), ("project", 6)):
            yield tag + "_" + name, side(q[:, k], row, col, n)
    null = actual[:, 1] * (1 - actual[wrong, 3]) - expected[:, 1] * (1 - expected[wrong, 3])
    yield "wrong_cover", side(null, row, col, n)
    yield "own_cover", side(actual[:, 5] - expected[:, 1] * (1 - expected[:, 3]), row, col, n)
    yield "new_line", side((actual[:, 5] - expected[:, 5]) * (1 - previous[:, 0]), row, col, n)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    keep = a["16_valid"] & a["32_valid"] & a["ok"]
    groups = units(dict(r=ids), r, dict(all=keep))
    with np.load(store("future")) as tmp:
        f = dict(tmp)
    row = f["row"]
    assert keep[row].all()
    pairs = units(dict(r=ids), r[row], dict(all=row >= 0, hidden=f["carry"][:, 0] == 0))
    with (
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as fit,
    ):
        for split in SPLITS:
            _, prior, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, fit, site
            )
            _, q = anchor(prior, duel, split)
            win = shift(health, integrate(t, dict(variants(prior, q, a["live"]))["side"]), integrate(t, prior), 1)
            risk = dict(carry=f["carry"])
            for key in ("state", "travel", "cue", "shuffle", "stale"):
                risk[key] = f[split + "_" + key]
            score(
                rows,
                d,
                pairs,
                split,
                "projection",
                {k: (x - f["y"]) ** 2 for k, x in risk.items()},
                ["line", "aim", "reverse", "support", "trade", "free", "lead"],
                "cue",
            )
            vals = dict(base=losses(b["win"], win))
            for tag, x in signals(f, split, len(r)):
                for strength in (0.1, 0.25, 0.5):
                    new = expit(logit(win.clip(1e-7, 1 - 1e-7)) + strength * x)
                    vals[tag + str(strength)] = losses(b["win"], new)
            score(rows, d, groups, split, "innovation", vals, ["win", "log"], "base")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithsurprise.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

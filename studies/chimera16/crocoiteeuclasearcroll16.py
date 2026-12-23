"""Marginalize all hypothetical first duels. Actual first pair is used only for a conditional diagnostic."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcbranch16 import ALLOW, ROLE, TIME, inputs, store
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezenithsequence16 import curves
from crocoiteeuclasezephyrsequence16 import (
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
    reduce,
    refs,
    score,
    sequence,
    shift,
    spread,
    table,
    timeline,
    truth,
    units,
    variants,
    wake,
)

TAGS = ("roster", "duel", "motion", "cue", "stale", "shuffle")


def conditional(b, f, row, col, split, x, weights):
    # Sum exp(logit) by continuation role before applying role and time offsets.
    out = np.zeros((len(row), 3, 4))
    seen = np.zeros(len(row), bool)
    for w, te in zip(weights, b[split + "_te"], strict=True):
        idx = np.where(te[row])[0]
        assert not seen[idx].any()
        seen[idx] = True
        base = np.exp(x[te] @ w[:-5]) * f["mask"][te]
        sums = base @ (ALLOW[:, :, None] * ROLE).transpose(0, 2, 1).reshape(200, 50).T
        local = np.cumsum(te) - 1
        logits = sums.reshape(-1, 50, 4)[local[row[idx]], col[idx]]
        logits *= np.exp(np.r_[w[-5:-2], 0])
        odds = logits[:, None] * np.exp(TIME @ w[-2:])[None, :, None]
        out[idx] = odds / (1 + odds.sum(2, keepdims=True))
        # Direct enumeration checks the factorization for a sample of each fold.
        sample = idx[:32]
        for i, tick in enumerate(TIME):
            first = col[sample]
            raw = np.exp(x[row[sample]] @ w[:-5] + ROLE[first, :, :3] @ w[-5:-2] + tick @ w[-2:])
            raw *= ALLOW[first] & f["mask"][row[sample]]
            mass = raw / (1 + raw.sum(1, keepdims=True))
            np.testing.assert_allclose(out[sample, i], (mass[:, :, None] * ROLE[first]).sum(1), atol=1e-10)
    assert seen.all() and (out.sum(2) < 1).all()
    return out


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    rows = []
    target = np.eye(11)[label]
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(store("data")) as f:
        arc = dict(f)
    row, col = np.where(pair["mask"])
    with (
        np.load(prior("branch")) as branch,
        np.load(prior("net")) as net,
        np.load(zen("precision")) as bank,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
        np.load(store("branch")) as params,
    ):
        for split in SPLITS:
            keep, risk, m, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            groups = units(dict(r=ids), r, dict(all=keep))
            observed = keep & pair["y"].any(1)
            ix = np.where(pair["y"][row, col] & observed[row])[0]
            assert np.array_equal(row[ix], np.where(observed)[0])
            bins = (t[observed, 0] - 33) // 32
            selected = units(dict(r=ids), r, dict(given=observed))
            price = table(b, split, label, keep)
            _, q = anchor(risk, duel, split)
            win = shift(health, integrate(m, dict(variants(risk, q, a["live"]))["side"]), integrate(m, risk), 1)
            vals = {}
            diagnostic = {}
            paths = dict(curves(timeline(net, split, a), bank, split))
            ref = branch[split + "_help_bins"]
            initial = (price * sequence(row, col, paths["clock"], ref)).sum(1)
            cue = None
            for key in ("help", *TAGS, "blend"):
                if key == "help":
                    after = ref
                elif key == "blend":
                    after = (ref + cue) / 2
                else:
                    after = conditional(b, pair, row, col, split, inputs(pair, arc, key), params[split + "_" + key])
                    if key == "cue":
                        cue = after
                actual = target[:, 3:].reshape(-1, 2, 4).sum(1)
                check = np.zeros_like(actual)
                check[observed] = after[ix, bins]
                delta = check - actual
                diagnostic[key] = np.c_[
                    (delta**2).sum(1) + delta.sum(1) ** 2, delta.sum(1) ** 2, delta[:, 0] ** 2, delta[:, 1] ** 2
                ]
                pred = sequence(row, col, paths["forward"], after)
                p = (price * pred).sum(1)
                updated = shift(win, p, initial, 1)
                vals[key] = np.c_[
                    ((pred - target) ** 2).sum(1), (reduce(pred) - reduce(target)) ** 2, losses(b["win"], updated)
                ]
            for base in ("cue", "help"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "roll",
                    vals,
                    ["law", "second", "reply", "streak", "back", "win", "winlog"],
                    base,
                )
                score(rows, d, selected, split, "conditional", diagnostic, ["law", "second", "reply", "streak"], base)
            print(split, observed.sum(), keep.sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcroll.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

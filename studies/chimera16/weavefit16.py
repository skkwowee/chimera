"""Three-second survival sets using a conditional binary graphical model.

Each live slot has a unary loss score. Every pair has a symmetric feature
vector and contributes an extra score when both players die. Fit all
one-player conditional logits with shared coefficients (pseudolikelihood).
Other losses enter only on the training side of the split. At test time
sum over all 1,024 candidate loss sets, masking players already out.
The plain model fits the same unary features without loss dependencies.
Control the headings in that model with delayed and rotated yaw/pitch.
No casualty labels are provided to the prediction function.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from ripplegrid16 import read
from ripplepath16 import SPLITS
from scipy.special import softmax
from volleyfirst16 import folds
from weavegrid16 import BITS, CELL, DIFF, LINKS, SETS, U, V, load


def distribution(unary, links, live):
    score = unary @ SETS.T
    if links is not None:
        score += links @ LINKS.T
    blocked = (~live) @ BITS
    score[(blocked[:, None] & np.arange(len(SETS))) != 0] = -np.inf
    return softmax(score, axis=1)


def path(split):
    return OUT / f"weavefit-{split}-local.npz"


def bank(split, t):
    with np.load(path(split)) as f:
        g = dict(f)
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(g[k], t[k])
    return g


def fit(split, d, t, g, n):
    r = t["r"]
    label = t["lag"] <= 192
    live = g["live"]
    row, actor = np.where(live)
    use, groups = folds(d, r, n, split)
    keys = ["plain", "joint", "base", "wrong", "stale"] if split == "strict" else ["plain", "joint"]
    out = {k: np.zeros(live.shape) for k in keys}
    terms = np.zeros((len(r), 45))
    seen = np.zeros(len(r), bool)
    y = label[row, actor]
    x = g["base"][row, actor].astype(float)
    plain = np.column_stack([x, g["current"][row, actor]])
    edges = g["edge"]
    # Organize by fold-specific training indices. For each loss taken
    # as the response, exclude that slot from every conditional term.
    assert not edges[:, np.arange(10), np.arange(10)].any()
    for m, (a, b) in enumerate(groups):
        tr, te = a[row], b[row]
        assert not seen[b].any() and not (tr & te).any()
        seen[b] = True
        cond = np.einsum("nijk,nj->nik", edges[a], label[a])[live[a]]
        for key in keys:
            if key == "joint":
                model = fitlog(np.column_stack([plain[tr], cond]), y[tr], 0.06)
                v = model.coef_[0]
                est = plain[te] @ v[: plain.shape[1]] + model.intercept_[0]
                terms[b] = edges[b][:, U, V] @ v[plain.shape[1] :]
            else:
                if key == "base":
                    data = x
                elif key == "plain":
                    data = plain
                else:
                    data = np.column_stack([x, g[key][row, actor]])
                model = fitlog(data[tr], y[tr], 0.06)
                est = model.decision_function(data[te])
            out[key][row[te], actor[te]] = est
        if m % 10 == 0:
            print(split, m, len(groups), flush=True)
    np.testing.assert_array_equal(use, seen)
    np.savez(path(split), use=use, r=t["r"], tick=t["tick"], terms=terms, **out)


def losses(p, code, y, live, duel):
    # Sum the squared errors for mutually exclusive states. Average
    # player errors over living slots within each observation.
    v = p @ SETS
    assert np.max(v[~live], initial=0) < 1e-10
    np.testing.assert_allclose(p.sum(1), 1)
    err = (v - y) ** 2

    def avg(mask):
        return (err * mask).sum(1) / mask.sum(1).clip(min=1)

    out = dict(player=avg(live), duel=avg(duel), other=avg(live & ~duel))
    for name, index in [("set", None), ("counts", CELL), ("margin", DIFF)]:
        u = p if index is None else p @ np.eye(index.max() + 1)[index]
        answer = code if index is None else index[code]
        correct = u[np.arange(len(y)), answer]
        out[name] = (u**2).sum(1) - 2 * correct + 1
        if name == "set":
            out["nll"] = -np.log(correct.clip(min=1e-12))
            out["miss"] = u.argmax(1) != answer
    return out


def batch(z, key, ix, live):
    if key == "marginal":
        v = distribution(z["joint"][ix], z["terms"][ix], live) @ SETS
        return distribution(np.log(v.clip(min=1e-12) / (1 - v).clip(min=1e-12)), None, live)
    return distribution(z[key][ix], z["terms"][ix] if key == "joint" else None, live)


def score(d, t, g):
    rows = []
    for split in SPLITS:
        z = bank(split, t)
        ix = np.flatnonzero(z["use"])
        code = (t["lag"] <= 192) @ BITS
        pairs = [("plain", "joint"), ("marginal", "joint")]
        if split == "strict":
            pairs.extend([(k, "plain") for k in ["base", "wrong", "stale"]])
        result = {}
        for key in sorted({v for pair in pairs for v in pair}):
            raw = []
            for start in range(0, len(ix), 512):
                u = ix[start : start + 512]
                live = g["live"][u]
                p = batch(z, key, u, live)
                raw.append(losses(p, code[u], SETS[code[u]], live, g["involved"][u]))
            result[key] = {k: np.concatenate([v[k] for v in raw]).astype(float) for k in raw[0]}
        for ref, model in pairs:
            for task, err in result[ref].items():
                if ref == "marginal" and task in ["duel", "other", "player"]:
                    continue
                keep = g["live"][ix].sum(1) > 2 if task == "other" else ix >= 0
                old = err[keep]
                new = result[model][task][keep]
                frame = d.iloc[t["r"][ix[keep]]]
                info = compare(frame, old - new, np.ones(len(frame)) / len(frame))
                rows.append(
                    dict(
                        split=split,
                        ref=ref,
                        model=model,
                        task=task,
                        n=len(old),
                        base=old.mean(),
                        score=new.mean(),
                        gain=(old - new).mean(),
                        **info,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "weavefit.csv", index=False)
    print(
        table.query("split=='strict' and (ref=='plain' or task=='set')")[
            ["task", "ref", "model", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    d = development()[0]
    t = read()
    g = load(t)
    n = len(load_forecasts()[0])
    if args.split:
        fit(args.split, d, t, g, n)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, d, t, g, n)
    score(d, t, g)


if __name__ == "__main__":
    main()

"""Separate hidden participation, opponent choice, and per-round alerts.
Tie rate comes only from training examples with multiple possible opponents."""

import numpy as np
import pandas as pd
from crocoiterouteeval16 import EDGE, FILE, OUT, TEN, development, first, g, loss, norm, sample, score, tie_rate, units
from crocoiteroutejoint16 import FILE as JOINT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(EDGE) as e, np.load(JOINT) as b, np.load(TEN) as c:
        s, q, w, valid, target, key, outside, screened, lag, o = [
            f[k] for k in ("s", "q", "w", "valid", "target", "key", "outside", "screened", "first", "opponent")
        ]
        s = s[q]
        for k, vec in dict(s=s, w=w, target=target).items():
            np.testing.assert_array_equal(b[k], vec)
        ix, k = e["ix"], e["k"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        hidden = outside & screened
        named = dict(all=w >= 0, hidden=hidden, choice=hidden & (valid.sum(1) > 1))
        plan = units(dict(r=ids), r, named)
        conditional = units(dict(r=ids), r, {key: a & (target < 5) for key, a in named.items()})
        idx = np.arange(len(s))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            tie = tie_rate(tr, te, s, target, valid)
            slot = c[split + "_full"][:, 8].astype(float)
            raw = np.zeros(valid.shape)
            raw[ix, k] = e[split + "_full"][:, 0]
            mass = raw.sum(1).clip(0, 1)
            choice = f[split + "_full"].astype(float)
            models = dict(slot=choice * (slot * (1 - tie))[:, None], edge=norm(raw) * (mass * (1 - tie))[:, None])
            for mode in ("full", "direct", "none", "mute", "simple", "reverse"):
                if split + "_" + mode in b:
                    models[mode] = b[split + "_" + mode][:, :5].astype(float)
            models["mean"] = (models["edge"] + models["full"]) / 2
            models["identity"] = choice * models["full"].sum(1, keepdims=True)
            mult = {}
            conditional_loss = {}
            for mode, a in models.items():
                hit = (a.sum(1) / (1 - tie)).clip(0, 1)
                pred = np.c_[norm(a) * (hit * (1 - tie))[:, None], 1 - hit, hit * tie]
                np.testing.assert_allclose(pred.sum(1), 1, atol=1e-5)
                assert not a[~valid].any()
                pick = a.argmax(1)
                joint = pred[idx, pick]
                mult[mode] = np.c_[loss(pred, target), (hit - (target != 5)) ** 2]
                conditional_loss[mode] = loss(norm(a), target.clip(max=4))
                if mode not in ("full", "edge", "slot", "mean"):
                    continue
                for cut in (0.3, 0.4, 0.5, 0.6, 0.7):
                    j = first(z, s, 32, w, joint, hidden, cut)
                    if not len(j):
                        continue
                    yes = j[pick[j] == target[j]]
                    wrong = j[(target[j] < 5) & (pick[j] != target[j])]
                    blank = j[target[j] == 5]
                    rows.append(
                        dict(
                            panel="alert",
                            scope="hidden",
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(j),
                            possible=len(plan["hidden"][0]),
                            hits=len(yes),
                            wrong=len(wrong),
                            quiet=len(blank),
                            forecast=joint[j].mean(),
                            lead=np.median(lag[yes]) if len(yes) else np.nan,
                            margin16=(lag[yes] >= 16).sum(),
                            other=(o[yes, pick[yes]] != key[yes]).sum(),
                        )
                    )
                    if mode == "full" and split == "strict" and cut == 0.5:
                        for group in (yes[o[yes, pick[yes]] != key[yes]], wrong, blank):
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
            score(rows, d, plan, split, "forecast", mult, ["sum", "log", "error", "involvement"], "full")
            score(rows, d, conditional, split, "identity", conditional_loss, ["sum", "log", "error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteroutecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

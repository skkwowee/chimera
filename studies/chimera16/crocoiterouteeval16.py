"""Compare shared opponent selection with edge probabilities. Fixed
alert times come from the previous Front involvement model only."""

import numpy as np
import pandas as pd
from crocoiterouteedge16 import FILE as EDGE
from crocoiterouteedge16 import NAMES
from crocoiteroutescore16 import FILE, OUT, TEN, development, first, g, loss, sample, score, tie_rate, units


def norm(p):
    return p / p.sum(1, keepdims=True).clip(1e-12)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(EDGE) as e, np.load(TEN) as b:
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
        s = s[q]
        ix, k, y = e["ix"], e["k"], e["y"]
        np.testing.assert_array_equal(e["s"], s[ix])
        np.testing.assert_array_equal(e["w"], w[ix])
        np.testing.assert_array_equal(e["p"], o[ix, k])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        hidden = outside & screened
        named = dict(all=w >= 0, other=outside, hidden=hidden, choice=hidden & (valid.sum(1) > 1))
        plan = units(dict(r=ids), r, named)
        edges = units(dict(r=ids), r[ix], {key: a[ix] for key, a in named.items()})
        conditional = units(dict(r=ids), r, {key: a & (target < 5) for key, a in named.items()})
        idx = np.arange(len(s))

        def packed(prob):
            x = np.zeros(valid.shape)
            x[ix, k] = prob
            return x

        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            edge = {
                key.removeprefix(split + "_"): e[key].astype(float) for key in e.files if key.startswith(split + "_")
            }
            direct = edge.pop("direct", None)
            score(rows, d, edges, split, "combat", {k: (p - y) ** 2 for k, p in edge.items()}, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    edges,
                    split,
                    "binary",
                    dict(full=(edge["full"][:, :1] - y[:, :1]) ** 2, direct=(direct - y[:, :1]) ** 2),
                    ["first"],
                    "full",
                )
            hit = b[split + "_full"][:, 8].astype(float)
            tie = tie_rate(tr, te, s, target, valid)
            raw = packed(edge["full"][:, 0])
            choice = f[split + "_full"].astype(float)
            prob = dict(
                shared=choice, edge=norm(raw), pair=norm(packed(edge["full"][:, 1])), hybrid=(choice + norm(raw)) / 2
            )
            predict = {k: np.c_[v * (hit * (1 - tie))[:, None], 1 - hit, hit * tie] for k, v in prob.items()}
            total = raw.sum(1).clip(0, 1)
            predict["raw"] = np.c_[norm(raw) * (total * (1 - tie))[:, None], 1 - total, total * tie]
            score(
                rows,
                d,
                plan,
                split,
                "forecast",
                {k: loss(p, target) for k, p in predict.items()},
                ["sum", "log", "error"],
                "shared",
            )
            score(
                rows,
                d,
                conditional,
                split,
                "identity",
                {k: loss(p, target.clip(max=4)) for k, p in prob.items()},
                ["sum", "log", "error"],
                "shared",
            )
            gate = first(z, s, 32, w, hit, hidden, 0.5)
            offers = dict(
                **{name: p.argmax(1) for name, p in prob.items()},
                nearest=np.where(valid, dist, np.inf).argmin(1),
                aim=np.where(valid, angle, np.inf).argmin(1),
                original=key % 5,
            )
            pair_loss = {name: (p[gate] != target[gate])[:, None].astype(float) for name, p in offers.items()}
            score(
                rows,
                d,
                units(dict(r=ids), r[gate], dict(fixed=gate >= 0)),
                split,
                "pick",
                pair_loss,
                ["error"],
                "shared",
            )
            for name, pred in predict.items():
                pick = pred[:, :5].argmax(1)
                joint = pred[idx, pick]
                for cut in (0.3, 0.4, 0.5, 0.6, 0.7):
                    j = first(z, s, 32, w, joint, hidden, cut)
                    if not len(j):
                        continue
                    yes = j[pick[j] == target[j]]
                    rows.append(
                        dict(
                            panel="joint",
                            design=name,
                            scope="hidden",
                            split=split,
                            cut=cut,
                            n=len(j),
                            possible=len(plan["hidden"][0]),
                            forecast=joint[j].mean(),
                            correct=len(yes),
                            unique=(target[j] < 5).sum(),
                            quiet=(target[j] == 5).sum(),
                            lead=np.median(lag[yes]) if len(yes) else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiterouteeval.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

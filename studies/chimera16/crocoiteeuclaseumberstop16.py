"""Compare value-of-waiting penalties using a strictly chronological stream."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import score, units
from crocoiteeuclasetalcnet16 import OUT, cache
from crocoiteeuclaseumbervalue16 import CUTS, SPLITS, dest, load, path


def choices(f, net, val, a, split, m, tag, cut):
    base = f"{split}_16_32_"
    late = f"{split}_32_{m}_"
    early = f[base + tag][:, 1]
    later = f[late + tag][:, 1]
    h = (m == 32) * 1
    k = base + tag + "_"
    raw = net[k + "test"]
    rawlate = net[late + tag + "_test"]
    full = val[k + "full"][:, h, CUTS.index(cut)]

    def discount(p, d):
        # A common subtraction leaves the selected slot unchanged.
        return p - d[:, None]

    op = full[:, 0].clip(0, 0.5)
    future = full[:, 2].clip(0, 0.5)
    realized = full[:, 1].clip(0, 0.5)
    wrong = val[k + "wrong"][:, h, CUTS.index(cut), 0].clip(0, 0.5)
    scalar = val[k + "score"][:, h, CUTS.index(cut), 0].clip(0, 0.5)
    out = dict(
        both=(early, later),
        first=(early, None),
        last=(None, later),
        weight=(early * 0.85, later),
        flat=(early - 0.05, later),
        learn=(discount(early, op), later),
        half=(discount(early, op * 0.5), later),
        score=(discount(early, scalar), later),
        wrong=(discount(early, wrong), later),
        future=(discount(early, future), later),
        reward=(discount(early, realized), later),
        raw=(raw, rawlate),
        rawlearn=(discount(raw, op), rawlate),
    )
    return out


def streams(s, t, r, a):
    valid = np.r_[a["16_valid"], a["32_valid"]]
    ix = np.flatnonzero(valid)
    anchors = ix % len(s)
    h = np.where(ix < len(s), 16, 32)
    order = np.lexsort((s[anchors], t[anchors] + h, r[anchors]))
    return ix[order], anchors[order], h[order]


def pick(plan, s, t, r, p, q):
    ix, j, h = plan
    grid = np.vstack([p if p is not None else np.full_like(q, -1), q if q is not None else np.full_like(p, -1)])
    w = grid.argmax(1)[ix]
    v = grid.max(1)[ix]
    order = np.lexsort((s[j], -v, t[j] + h, r[j]))
    return j[order], h[order], w[order], v[order]


def evaluate(r, j, h, w, v, a, m, cut, n):
    if cut > 1:
        peak = np.full(n, -2.0)
        np.maximum.at(peak, r[j], v)
        limit = np.sort(peak)[-cut]
    else:
        limit = cut
    take = np.flatnonzero(v >= limit)
    take = take[np.unique(r[j[take]], return_index=True)[1]]
    if cut > 1:
        assert len(take) == cut
    i = j[take]
    hz = h[take]
    correct = a["y"][i, w[take]]
    lead = a["lag"][i] - hz
    hit = correct & (lead >= np.where(hz == 16, 32, m))
    assert (lead[hit] >= m).all()
    x = np.zeros((n, 8))
    x[r[i]] = np.c_[
        np.ones(len(i)), hit, correct & ~hit, ~correct, hit * lead / 64, hit & (lead >= 32), hz == 16, (4 * hit - 1) / 3
    ]
    return x, take, hit, lead


METRICS = ["calls", "hits", "late", "miss", "lead", "halfsecond", "early", "utility"]


def main():
    b, z, d, _ = load()
    s = b["s"]
    t = z["t"][s]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    plan = streams(s, t, r, a)
    groups = units(dict(r=ids), np.arange(len(ids)), dict(all=np.isin(np.arange(len(ids)), r[a["16_valid"]])))
    with np.load(cache("forecast")) as f, np.load(dest("net")) as net, np.load(dest("value")) as val:
        for split in SPLITS:
            for m in (16, 32):
                for tag in ("dosemotion", "response"):
                    for cut in (0.25, 0.30, 400, 700):
                        vals = {}
                        for name, pair in choices(f, net, val, a, split, m, tag, cut if cut < 1 else 0.25).items():
                            j, h, w, v = pick(plan, s, t, r, *pair)
                            x, take, hit, lead = evaluate(r, j, h, w, v, a, m, cut, len(ids))
                            vals[name] = x
                            if tag == "dosemotion" and split == "strict" and cut in (0.25, 700):
                                print(
                                    m,
                                    cut,
                                    name,
                                    len(take),
                                    hit.sum(),
                                    x[:, 2].sum(),
                                    x[:, 5].sum(),
                                    np.median(lead[hit]) * 1000 / 64,
                                )
                        score(rows, d, groups, split, f"{tag}_{m}_{cut}", vals, METRICS, "both")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberstop.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

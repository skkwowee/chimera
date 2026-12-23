"""First alarm on a two-clock stream. No first-clock eligibility check uses future survival."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import score, units
from crocoiteeuclasetalcnet16 import OUT, SPLITS, cache, load, path


def policies(f, split, a):
    def read(h, m, tag="dosemotion"):
        return f[f"{split}_{h}_{m}_{tag}"][:, 1]

    p = read(16, 32)
    q = read(32, 16)
    old = read(16, 32, "prior")
    later = read(32, 16, "prior")
    p = np.where(a["16_valid"][:, None], p, 0)
    agree = p.argmax(1) == q.argmax(1)
    for tag, early, late in (
        ("prior", old, later),
        ("both", p, q),
        ("confirm", None, q * agree[:, None]),
        ("persist", None, np.minimum(p, q)),
        ("mean", None, (p + q) / 2),
        ("fresh", None, q),
        ("first", p, None),
        ("strong", np.where(p >= 0.35, p, 0), q),
        ("surprise", None, q + 0.25 * (q - p)),
    ):
        seq = []
        if early is not None:
            seq.append((16, early))
        if late is not None:
            seq.append((32, late))
        yield tag, seq


def stream(s, t, r, a, seq):
    out = []
    for h, p in seq:
        ix = np.flatnonzero(a[str(h) + "_valid"])
        slot = p[ix].argmax(1)
        v = p[ix, slot]
        out.append((ix, slot, v, np.full(len(ix), h)))
    ix, slot, v, h = [np.concatenate(x) for x in zip(*out, strict=True)]
    order = np.lexsort((s[ix], -v, t[ix] + h, r[ix]))
    return ix[order], slot[order], v[order], h[order]


def calls(r, ix, v, cut):
    pick = np.flatnonzero(v >= cut)
    return pick[np.unique(r[ix[pick]], return_index=True)[1]]


def main():
    b, z, d, _ = load()
    s = b["s"]
    t = z["t"][s]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    eligible = np.isin(np.arange(len(ids)), r[a["16_valid"] | a["32_valid"]])
    groups = units(dict(r=ids), np.arange(len(ids)), dict(all=eligible))
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            grids = {k: {} for k in (0.25, 0.30, 400, 700)}
            for tag, seq in policies(f, split, a):
                ix, slot, v, h = stream(s, t, r, a, seq)
                peak = np.full(len(ids), -1.0)
                np.maximum.at(peak, r[ix], v)
                for key, vals in grids.items():
                    cut = key if key < 1 else np.sort(peak)[-key]
                    take = calls(r, ix, v, cut)
                    if key > 1:
                        assert len(take) == key and cut > 0
                    j = ix[take]
                    clock = h[take]
                    correct = a["y"][j, slot[take]]
                    late = correct & (a["lag"][j] < 48)
                    hit = correct & ~late
                    lag = a["lag"][j] - clock
                    assert (lag[hit] >= 16).all()
                    x = np.zeros((len(ids), 8))
                    x[r[j]] = np.c_[
                        np.ones(len(j)),
                        hit,
                        late,
                        ~correct,
                        hit * lag / 64,
                        hit & (lag >= 32),
                        clock == 16,
                        (4 * hit - 1) / 3,
                    ]
                    vals[tag] = x
                    if split == "strict":
                        print(
                            tag,
                            key,
                            len(take),
                            hit.sum(),
                            late.sum(),
                            (hit & (lag >= 32)).sum(),
                            np.median(lag[hit]) * 1000 / 64,
                        )
            for key, vals in grids.items():
                score(
                    rows,
                    d,
                    groups,
                    split,
                    str(key),
                    vals,
                    ["calls", "hits", "late", "miss", "lead", "halfsecond", "early", "utility"],
                    "fresh",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcstream.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

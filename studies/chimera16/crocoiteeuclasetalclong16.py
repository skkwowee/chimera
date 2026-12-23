"""Compare action times holding minimum useful lead fixed at half a second."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import score, units
from crocoiteeuclasetalcnet16 import OUT, SPLITS, cache, load, path
from crocoiteeuclasetalcstream16 import calls, stream


def policies(f, split, a):
    def read(h, m, tag="dosemotion"):
        return f[f"{split}_{h}_{m}_{tag}"][:, 1]

    p = read(16, 32)
    q = read(32, 32)
    alt = read(32, 16)
    for tag, early, late in (
        ("prior", read(16, 32, "prior"), read(32, 32, "prior")),
        ("both", p, q),
        ("late", None, q),
        ("first", p, None),
        ("strong", np.where(p >= 0.35, p, 0), q),
        ("strict", np.where(p >= 0.30, p, 0), q),
        ("weight", p * 0.85, q),
        ("boost", p * 1.15, q),
        ("short", None, alt),
        ("derived", None, np.minimum(q, alt)),
    ):
        seq = []
        if early is not None:
            seq.append((16, early))
        if late is not None:
            seq.append((32, late))
        yield tag, seq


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
                    late = correct & (a["lag"][j] - h[take] < 32)
                    hit = correct & ~late
                    lag = a["lag"][j] - clock
                    assert (lag[hit] >= 32).all()
                    x = np.zeros((len(ids), 8))
                    x[r[j]] = np.c_[
                        np.ones(len(j)),
                        hit,
                        late,
                        ~correct,
                        hit * lag / 64,
                        hit & (lag >= 48),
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
                            (hit & (lag >= 48)).sum(),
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
                    ["calls", "hits", "late", "miss", "lead", "threequarters", "early", "utility"],
                    "first",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalclong.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

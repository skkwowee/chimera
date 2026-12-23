"""Report-level first returner metrics. Conditional scores restricted to
two or more choices and at least one reply. No outcome filter at inference."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import curves, m
from crocoitepivottransfer16 import FILE as OLD
from crocoiteracescore16 import score
from crocoitewhonet16 import FILE, at, development, layout, sample


def normalize(p):
    return p / p.sum(1, keepdims=True).clip(1e-12)


def benchmark(z, r, u, b, ok):
    from crocoitefocusshift16 import opening

    a = at(z, 16)[opening(z)[0]][r]
    row = np.arange(len(r))

    def dist(idx):
        return np.linalg.norm(a[row, u, :3] - a[row, b[idx][r], :3], axis=1)

    def make(v):
        p = np.zeros(ok.shape)
        p[ok] = np.exp(-v / 450)
        return normalize(p)

    return dict(uniform=normalize(ok), near=make(dist("i")), victim=make(dist("j")), both=make(dist("i") + dist("j")))


def previous(p, ok):
    raw = np.zeros(ok.shape)
    raw[ok] = p
    anyhit = 1 - (1 - raw).prod(1)
    return np.c_[normalize(raw), anyhit], np.c_[normalize(raw / (1 - raw).clip(1e-8)), anyhit]


def compare(rows, d, b, r, split, ok, mass, ps, reference):
    possible = mass.sum(1) > 0
    multi = ok.sum(1) > 1
    rd = b["r"][np.unique(r)]

    def unit(mask):
        return rd[mask], lambda v: v[mask]

    units = dict(all=unit(multi | ~multi), multi=unit(multi))
    cond = dict(answer=unit(multi & possible))
    c = {}
    a = {}
    for k, v in ps.items():
        p = v[:, :4]
        prob = v[:, 4]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        assert np.max(p[~ok]) < 1e-6
        first = mass[np.arange(len(mass)), p.argmax(1)]
        joint = np.c_[p * prob[:, None], 1 - prob]
        actual = np.c_[mass, ~possible]
        a[k] = np.c_[((actual - joint) ** 2).sum(1), (prob - possible) ** 2, 1 - first]
        c[k] = np.c_[((mass - p) ** 2).sum(1), -(mass * np.log(p.clip(1e-12))).sum(1), 1 - first]
        on = multi & possible
        rows.append(
            dict(
                panel="summary",
                split=split,
                scope="answer",
                design=k,
                n=on.sum(),
                first=first[on].sum(),
                forecast=p.max(1)[on].mean(),
                reply=prob.mean(),
                observed=possible.mean(),
            )
        )
    score(rows, d, units, split, "joint", a, ["sum", "response", "miss"], reference)
    score(rows, d, cond, split, "choice", c, ["sum", "log", "miss"], reference)


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    ok, mass, t = [v[ids] for v in pack(masks["opening"])]
    rows = []
    with np.load(FILE) as f, np.load(OLD) as h:
        for split in ("strict", "teams", "maps"):
            ps = curves(f, b, split)
            old = curves(h, b, split)
            ps["raw"], ps["odds"] = previous(old["full"], ok)
            ps["seqraw"], ps["seqodds"] = previous(old["sequence"], ok)
            for k, p in benchmark(z, r, u, b, ok).items():
                ps[k] = np.c_[p, ps["full"][:, 4]]
            compare(rows, d, b, r, split, ok, mass, ps, "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhoscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

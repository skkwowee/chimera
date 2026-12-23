"""New movement vs continuation. Avoid conditioning on predicted scores.
Use current geometry for all methods. Score later geometry agreement separately."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import curves, m
from crocoitefocusreact16 import FILE, approach, at, development, g, inputs, opening, prepare, sample
from crocoitefocusverify16 import audit
from crocoitemapcarrier16 import fit
from crocoiteracescore16 import score


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, _, make = prepare(d, z)
    q, _ = opening(z)
    agreement, _, site = audit(d, z, b, allowed, target)
    feat = inputs(d, z, b, make)("simple")
    r, i = np.where(allowed & (np.arange(10) >= 5))
    x = feat[r, i]
    pre = x[:, 9] + x[:, 12]
    richer = inputs(d, z, b, make)
    cue = {k: richer(k)[r, i, 18:] for k in ("full", "listener", "mute", "source", "old", "blind")}
    masks = dict(all=np.ones(len(r), bool), slow=pre <= 75, progress=pre > 75, reverse=pre <= 0)
    poses = [at(z, h)[q] for h in (-32, -1, 16)]

    def line(a):
        v = approach(d, dict(x=a[:, None].repeat(2, axis=1), r=b["r"], live=np.ones(a.shape[:2], bool)))
        return -850 * np.log(v[r, i, site[r], 1].clip(1e-12))

    old, mid, now = map(line, poses)
    vec, cur = [(a[r, i, :3] - u[r, i, :3]) for a, u in zip(poses[1:], poses[:-1], strict=True)]
    mag = np.linalg.norm(cur, axis=1)
    proj = (vec * cur).sum(1) / (mag * np.linalg.norm(vec, axis=1)).clip(1)
    yy = target[r, i].astype(float)
    units = {}
    for k, mask in masks.items():
        count = np.bincount(r[mask], minlength=len(q))

        def reduce(v, mask=mask, count=count):
            return np.column_stack(
                [np.bincount(r[mask], weights=w, minlength=len(q))[count > 0] / count[count > 0] for w in v[mask].T]
            )

        units[k] = (b["r"][count > 0], reduce)
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            fold = cv[0][:, r], cv[1][:, r]
            ps = {"neural": curves(f, b, split)["full"][r, i]}
            early = np.c_[x[:, :15], old - mid, np.linalg.norm(vec, axis=1)]
            rich = np.c_[early, x[:, 15:], mid - now, mag, proj, proj * mag, mag * (mid - now), mag * pre]
            for k, a in cue.items():
                ps[k] = fit(np.c_[rich, a], yy, fold)
            ps["before"] = fit(early, yy, fold)
            ps["physical"] = fit(rich, yy, fold)
            ps["line"] = fit(np.c_[old - mid, mid - now, mag, proj, now], yy, fold)
            ps["nav"] = fit(np.c_[x[:, 0], pre, x[:, 15]], yy, fold)
            err = {k: np.c_[(p - yy) ** 2, (p - agreement[r, i, 2]) ** 2] for k, p in ps.items()}
            for ref in ("full", "physical"):
                score(rows, d, units, split, "motion_" + ref, err, ["shift", "supported"], ref)
            for k, mask in masks.items():
                rows.append(
                    dict(
                        panel="rate",
                        scope=k,
                        split=split,
                        design="full",
                        n=mask.sum(),
                        hits=yy[mask].sum(),
                        forecast=ps["full"][mask].mean(),
                        observed=yy[mask].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusextra.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()

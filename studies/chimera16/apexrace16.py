"""Piecewise competing rates for ten-player personal and mutual exchange timing.

Convert early and late personal mass to integrated hazards conditional
on no earlier exchange for that player. Combine each shooter's rate
with the victim's corresponding estimate. Use all links in the race
for round-first damage. For reciprocal pairs, compete against links
incident to either endpoint. For personal forecasts, use just links
incident to that player. Ties use the same conventions as prismfit,
prismmatch and edgeboard respectively. All time bins share a cutoff.
"""

import numpy as np
import pandas as pd
from apexfit16 import MODES, joint, read, target, total
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development
from prismboard16 import BACK, load
from prismflow16 import incidence
from prismmatch16 import truth
from reticleevent16 import data
from strandfit16 import SPLITS


def rates(v, z, ordered=True):
    m = v["use"][z["row"]]
    slots = z["owner"][m]
    rows = (np.cumsum(v["use"]) - 1)[z["row"][m]]
    y = joint(v, ordered)[:, :20].reshape(-1, 2, 10)
    mass = y.sum(2)
    survival = np.c_[np.ones(len(y)), 1 - mass[:, 0]]
    hazard = -np.log1p(-mass / survival)
    per = y * (hazard / mass.clip(min=1e-35))[:, :, None]
    table = np.zeros((v["use"].sum(), 10, 2, 10))
    table[rows, slots] = per
    q = table.swapaxes(1, 2)
    left = q[:, :, :, :5].reshape(-1, 2, 50)
    right = q[:, :, :, 5:].reshape(-1, 2, 50)[:, :, BACK]
    return left, right, rows, slots


def race(hazard, rows, slots):
    def first(rate, total):
        return rate * incidence(total) * np.exp(-np.stack([np.zeros_like(total[:, 0]), total[:, 0]], axis=1))

    link = hazard + hazard[:, :, BACK]
    own = link.reshape(-1, 2, 10, 5).sum(3)
    all_rates = hazard.sum(2, keepdims=True)
    union = own[:, :, I] + own[:, :, J] - link
    pair = first(link, union)[:, :, :25]
    opening = first(hazard, all_rates)
    both = np.concatenate([a.reshape(-1, 2, 10, 5) for a in [hazard, hazard[:, :, BACK]]], axis=3)
    personal = first(both, own[:, :, :, None])[rows, :, slots].reshape(-1, 20)
    personal = np.c_[personal, np.exp(-own.sum(1)[rows, slots])]
    np.testing.assert_allclose(personal.sum(1), 1)
    grid = pair.sum(1).reshape(-1, 5, 5)
    for axis in (1, 2):
        assert grid.sum(axis).max() <= 1 + 1e-8
    none = np.exp(-all_rates.sum(1))
    np.testing.assert_allclose(opening.sum((1, 2)) + none[:, 0], 1)
    return dict(person=personal, pair=pair, directed=first(hazard, union), opening=opening, none=none)


def outcomes(t, m):
    y = truth(t)[0][m]
    delay = t["hurt"][m]
    tick = np.minimum(delay, delay[:, BACK])[:, :25]
    yes = np.stack([y & (tick < 64), y & (tick >= 64)], 1)
    first = delay.min(1)
    winners = (delay == first[:, None]) & (first[:, None] <= 192)
    share = winners / winners.sum(1, keepdims=True).clip(min=1)
    early = (first < 64)[:, None]
    opening = np.stack([share * early, share * ~early], 1)
    return dict(pair=yes.astype(float), opening=opening, none=(first > 192)[:, None].astype(float))


def losses(p, t):
    def vec(a):
        return (a * a).reshape(len(a), -1).sum(1)

    x = p["pair"] - t["pair"]
    g = p["opening"] - t["opening"]
    r = p["person"] - t["person"]
    no = (p["none"] - t["none"])[:, 0] ** 2
    return dict(
        pair=vec(x.sum(1)),
        timed_pair=vec(x),
        late_pair=vec(x[:, 1]),
        early_pair=vec(x[:, 0]),
        opening=vec(g.sum(1)) + no,
        timed_opening=vec(g) + no,
        none=no,
        person=vec(total(p["person"]) - total(t["person"])),
        timed_person=vec(r),
    )


def run(d, z, t, split):
    f = read(split)
    use = f["use"]
    r = z["r"][use]
    y = outcomes(t, use)
    m = use[z["row"]]
    y["person"] = target(z)[m]
    left, right, rows, slots = rates(f, z)
    methods = {}
    p = race(np.sqrt(left * right), rows, slots)
    np.testing.assert_allclose(p["directed"][:, :, :25] + p["directed"][:, :, BACK[:25]], p["pair"], atol=1e-10)
    methods["geo"] = losses(p, y)
    np.savez(OUT / f"apexrace-{split}-local.npz", r=r, **{k: v for k, v in p.items() if k != "person"})
    methods["mean"] = losses(race((left + right) * 0.5, rows, slots), y)
    methods["shooter"] = losses(race(left, rows, slots), y)
    methods["victim"] = losses(race(right, rows, slots), y)
    for key in ["shared", *(MODES[1:] if split == "strict" else [])]:
        a, b, _, _ = rates(f if key == "shared" else read(split, key), z, key != "shared")
        methods[key] = losses(race(np.sqrt(a * b), rows, slots), y)
    with np.load(OUT / f"prismflow-{split}-local.npz") as base:
        np.testing.assert_array_equal(base["r"], r)
        opening = np.c_[y["opening"].sum(1), y["none"]]
        np.testing.assert_allclose(opening, base["truth"])
        methods["prism"] = dict(
            pair=((base["reciprocal"] - y["pair"].sum(1)) ** 2).sum(1),
            opening=((base["geo"] - opening) ** 2).sum(1),
            person=((base["personal"] - total(y["person"])) ** 2).sum(1),
        )
    if split == "strict":
        with np.load(OUT / "edgejoint-local.npz") as base:
            np.testing.assert_array_equal(base["r"], r)
            methods["direct"] = dict(opening=((base["full"] - opening) ** 2).sum(1))
    output = []
    frames = [d.iloc[r], d.iloc[r[rows]]]
    for ref, values in methods.items():
        if ref == "geo":
            continue
        for task, a in values.items():
            fr = frames[int("person" in task)]
            b = methods["geo"][task]
            w = np.ones(len(fr)) / len(fr)
            output.append(
                dict(
                    split=split,
                    ref=ref,
                    task=task,
                    n=len(fr),
                    base=w @ a,
                    score=w @ b,
                    gain=w @ (a - b),
                    **compare(fr, a - b, w),
                )
            )
    print(split, flush=True)
    return output


def main():
    d = development()[0]
    z = load()
    t = data()
    np.testing.assert_array_equal(z["r"], t["r"])
    df = pd.DataFrame([row for split in SPLITS for row in run(d, z, t, split)])
    df.to_csv(OUT / "apexrace.csv", index=False)
    print(
        df.query("split=='strict' and (ref=='prism' or task in ['opening','late_pair'])")
        .iloc[:, :7]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

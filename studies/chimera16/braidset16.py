"""Assign names from ordered gun paths at exactly fixed all-cause counts.

At a preplant pause there are 56 possible sets G of up to two opposing
firearm victims and 1,024 total loss sets S. For each G and final count
cell require S to contain G. Use the linked logit conditional on those
constraints for any residual losses. A sparse incidence table allows
summing over the 2,051 ordered paths without sampling or observing a
future action. G need not be the first deaths by other weapons.

Reuse ranks second kills via the pause's first-link scores, keeping the
same first-edge mass conditional on two gun deaths before projecting to
the original gun count law. Shift rotates gun victims among live allies.
The linked baseline, payoffs and distributions of final counts never
change in these comparisons. Scores use equal pauses except win, which
weights series, then rounds and clocks equally. Intervals condition on
fitted development forecasts.
"""

import argparse

import numpy as np
import pandas as pd
from braidtail16 import SPLITS, baseline, read
from commitstrict16 import compare
from firstrike16 import J
from gapfresh16 import rotate
from history16 import OUT, development
from order16 import weights
from scipy.sparse import csr_matrix
from scipy.special import expit
from strandcount16 import STRATA
from strandfit16 import bank
from strandgrid16 import grid, targets
from strandmerge16 import ASSIGN, calibrate
from volleygrid16 import SECOND
from weavefit16 import distribution
from weavegrid16 import BITS, CELL, COUNT, SETS

GUN = np.flatnonzero(COUNT.sum(1) <= 2)
GROUP = (COUNT[GUN, None] == STRATA).all(2).argmax(1)
GROUPS = np.eye(6)[GROUP]
CODE = np.r_[0, BITS[J], (BITS[J, None] + BITS[J[SECOND]]).ravel()]
REDUCE = csr_matrix((np.ones(len(CODE)), (np.arange(len(CODE)), np.searchsorted(GUN, CODE))), shape=(len(CODE), 56))
np.testing.assert_array_equal(GUN[np.searchsorted(GUN, CODE)], CODE)


def incidence():
    first, total = np.where((GUN[:, None] & np.arange(1024)) == GUN[:, None])
    row = 36 * first + CELL[total]
    m = csr_matrix((np.ones(len(row)), (row, total)), shape=(56 * 36, 1024))
    active = np.flatnonzero(m.getnnz(axis=1))
    return m[active], active // 36, active % 36


M, A, B = incidence()
MT = M.T.tocsr()


def rates(split, r, live):
    with np.load(OUT / f"volleyjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        none = f["full"][:, 0]
        one = f["single"]
        two = f["two"]
    with np.load(OUT / f"volleyfirst-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        first = f["full"]
    out = {k: [] for k in ("ordered", "reuse", "shift")}
    for s in range(0, len(r), 512):
        u = slice(s, s + 512)

        def collapse(joint, u=u):
            v = np.column_stack([none[u], one[u], joint.reshape(len(joint), -1)])
            return v @ REDUCE

        raw = collapse(two[u])
        out["ordered"].append(raw)
        rank = first[u][:, SECOND]
        rank /= rank.sum(2, keepdims=True).clip(min=1e-30)
        out["reuse"].append(collapse(rank * two[u].sum(2, keepdims=True)))
        peer = rotate(live[u])
        code = (BITS[peer] @ SETS[GUN].T).astype(int)
        shift = np.zeros_like(raw)
        ix, j = np.nonzero(raw)
        shift[ix, np.searchsorted(GUN, code[ix, j])] = raw[ix, j]
        np.testing.assert_allclose(shift @ GROUPS, raw @ GROUPS, atol=1e-9)
        out["shift"].append(shift)
    return {k: np.vstack(v) for k, v in out.items()}


def combine(p, raw, start, residual, counts, den):
    mass = raw @ GROUPS
    assert not ((mass == 0) & (start > 1e-8)).any()
    mix = raw * (start / mass.clip(min=1e-40))[:, GROUP]
    np.testing.assert_allclose(mix @ GROUPS, start, atol=1e-8)
    target = mix[:, A] * residual[:, GROUP[A], B]
    assert target[den == 0].max(initial=0) < 1e-9
    ratio = np.divide(target, den, out=np.zeros_like(den), where=den > 0)
    ans = p * (MT @ ratio.T).T
    ans /= ans.sum(1, keepdims=True)
    np.testing.assert_allclose(ans @ ASSIGN, counts, atol=2e-8)
    return ans


def path(split):
    return OUT / f"braidset-{split}-local.npz"


def error(p, y, live, price):
    prob = p @ SETS
    truth = (y @ BITS).astype(int)
    at = p[np.arange(len(p)), truth]
    assert np.max(prob[~live], initial=0) < 1e-10
    np.testing.assert_allclose(p.sum(1), 1)
    return dict(
        player=((prob - y) ** 2).sum(1) / live.sum(1),
        exact=(p * p).sum(1) - 2 * at + 1,
        nll=-np.log(at.clip(min=1e-12)),
        pick=y[np.arange(len(p)), prob.argmax(1)].astype(float),
        win=(p * price).sum(1),
        risk=prob,
    )


def build(split):
    z = read(split)
    r = z["r"]
    f = bank(split)
    g = grid()
    live = g["live"][r]
    assert f["use"][r].all() and not g["post"][r].any()
    raw = rates(split, r, live)
    np.testing.assert_allclose(raw["ordered"] @ GROUPS, z["start"], atol=1e-6)
    label = targets()[r] > 0
    results = {}
    for s in range(0, len(r), 256):
        u = slice(s, s + 256)
        i = r[u]
        p = distribution(f["joint"][i], f["terms"][i], live[u])
        den = (M @ p.T).T
        counts = z["counts"][u]
        alternatives = dict(linked=calibrate(p, counts))
        for k, v in raw.items():
            alternatives[k] = combine(p, v[u], z["start"][u], z["residual"][u], counts, den)
        alternatives["half"] = (alternatives["ordered"] + alternatives["linked"]) / 2
        price = expit(z["base"][u][:, CELL] + z["price"][u] @ SETS.T)
        for k, q in alternatives.items():
            for task, a in error(q, label[u], live[u], price).items():
                results.setdefault(k + "_" + task, []).append(a)
        if s % 5120 == 0:
            print(split, s, flush=True)
    out = {k: np.concatenate(v) for k, v in results.items()}
    with np.load(baseline(split)) as b:
        np.testing.assert_allclose(out["linked_win"], b["linked"][r], atol=1e-7)
        for k in ["count", "direct"]:
            out[k + "_win"] = b[k][r]
    np.savez(path(split), r=r, **out)


def score():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            z = dict(f)
        r = z["r"]
        masks = dict(all=r >= 0)
        if split == "strict":
            masks.update(cold=g["hidden"][r] & g["quiet"][r], open=~g["hidden"][r])
        for scope, m in masks.items():
            frame = d.iloc[r[m]]
            uniform = np.ones(len(frame)) / len(frame)
            for ref, key in [
                ("linked", "ordered"),
                ("reuse", "ordered"),
                ("shift", "ordered"),
                ("linked", "half"),
                ("direct", "ordered"),
                ("count", "ordered"),
            ]:
                if scope != "all" and ref in ["count", "direct"]:
                    continue
                for task in ["exact", "player", "win", "pick", "nll"]:
                    if ref + "_" + task not in z:
                        continue
                    old = z[ref + "_" + task][m]
                    new = z[key + "_" + task][m]
                    w = uniform
                    if task == "win":
                        w = weights(frame)
                        old = (old - frame.win.to_numpy()) ** 2
                        new = (new - frame.win.to_numpy()) ** 2
                    delta = old - new if task != "pick" else new - old
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            ref=ref,
                            model=key,
                            task=task,
                            n=len(frame),
                            base=w @ old,
                            score=w @ new,
                            gain=w @ delta,
                            **compare(frame, delta, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "braidset.csv", index=False)
    print(
        df.query("scope=='all' and (split=='strict' or (task=='exact' and ref=='linked'))")[
            ["split", "ref", "model", "task", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()

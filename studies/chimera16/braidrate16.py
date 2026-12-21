"""Transfer the stronger first-shot and follow-up models to all-cause losses.

The reply mixture and its opening forecast variants generate gun victim
sets. Keep the held residual laws, conditional scores among extra names
and the same round payoff throughout. Names changes only who is assigned
to each gun count. Counts changes the gun counts alone. Pressure changes
both. Attack swaps only the opening pair model relative to pressure.
"""

import argparse

import numpy as np
import pandas as pd
from braidset16 import GROUPS, GUN, M, combine, error, rates
from braidset16 import path as prev
from braidtail16 import SPLITS, read
from breachgrid16 import MASK
from commitstrict16 import compare
from history16 import OUT, development
from order16 import weights
from scipy.special import expit
from strandfit16 import bank
from strandgrid16 import grid, targets
from strandmerge16 import ASSIGN
from weavefit16 import distribution
from weavegrid16 import BITS, CELL, DIFF, SETS

INDEX = np.argsort(MASK @ BITS)
np.testing.assert_array_equal((MASK @ BITS)[INDEX], GUN)
BALANCE = np.eye(11)[DIFF]


def path(split):
    return OUT / f"braidrate-{split}-local.npz"


def build(split):
    f = bank(split)
    z = read(split)
    r = z["r"]
    live = grid()["live"][r]
    old = rates(split, r, live)["ordered"]
    with np.load(OUT / f"breachgrid-{split}-local.npz") as f0:
        np.testing.assert_array_equal(r, f0["r"])
        attack = f0["attack"][:, INDEX]
        pressure = f0["pressure"][:, INDEX]

    # Exchange opportunity P(any gun death) while preserving the entire
    # conditional victim set distribution whenever gun deaths occur.
    def swap_rate(law, rate):
        ans = law.copy()
        ans[:, 0] = rate[:, 0]
        ans[:, 1:] *= rate[:, 1:].sum(1, keepdims=True) / law[:, 1:].sum(1, keepdims=True).clip(min=1e-50)
        np.testing.assert_allclose(ans.sum(1), 1, atol=1e-7)
        return ans, ans @ GROUPS

    paths = dict(
        rate=swap_rate(pressure, attack),
        reverse=swap_rate(attack, pressure),
        assign=(attack, pressure @ GROUPS),
        ordered=(old, z["start"]),
        pressure=(pressure, pressure @ GROUPS),
        attack=(attack, attack @ GROUPS),
        names=(pressure, z["start"]),
        counts=(old, pressure @ GROUPS),
    )
    y = targets()[r] > 0
    out = {}
    sets = {k: np.zeros((len(r), 1024)) for k in ["pressure", "attack", "rate"]}
    for s in range(0, len(r), 256):
        u = slice(s, s + 256)
        i = r[u]
        p = distribution(f["joint"][i], f["terms"][i], live[u])
        den = (M @ p.T).T
        price = expit(z["base"][u][:, CELL] + z["price"][u] @ SETS.T)
        truth = (y[u] @ BITS).astype(int)
        for k, (raw, start) in paths.items():
            counts = (start[u, :, None] * z["residual"][u]).sum(1)
            q = combine(p, raw[u], start[u], z["residual"][u], counts, den)
            if k in sets:
                sets[k][u] = q
            result = error(q, y[u], live[u], price)
            result["margin"] = ((q @ BALANCE - BALANCE[truth]) ** 2).sum(1)
            result["counts"] = ((counts - ASSIGN[truth]) ** 2).sum(1)
            for task, a in result.items():
                out.setdefault(k + "_" + task, []).append(a)
        if s % 5120 == 0:
            print(split, s, flush=True)
    a = {k: np.concatenate(v) for k, v in out.items()}
    with np.load(prev(split)) as f0:
        np.testing.assert_array_equal(r, f0["r"])
        for k in ["risk", "win", "exact"]:
            np.testing.assert_allclose(a["ordered_" + k], f0["ordered_" + k])
        a["direct_win"] = f0["direct_win"]
    np.savez(path(split), r=r, **a)
    for key, values in sets.items():
        np.save(OUT / f"braidrate-{split}-{key}-local.npy", values)


def score():
    rows = []
    d = development()[0]
    g = grid()
    for split in SPLITS:
        with np.load(path(split)) as f:
            z = dict(f)
        r = z["r"]
        masks = dict(all=r >= 0)
        if split == "strict":
            masks.update(cold=g["quiet"][r] & g["hidden"][r], open=~g["hidden"][r])
        for scope, m in masks.items():
            frame = d.iloc[r[m]]
            for ref, key in [
                ("ordered", "pressure"),
                ("pressure", "rate"),
                ("attack", "rate"),
                ("reverse", "pressure"),
                ("pressure", "assign"),
                ("attack", "pressure"),
                ("counts", "pressure"),
                ("names", "pressure"),
                ("direct", "pressure"),
            ]:
                if scope != "all" and ref not in ("ordered", "attack"):
                    continue
                for task in ["exact", "player", "nll", "margin", "counts", "win"]:
                    if ref + "_" + task not in z or (ref == "counts" and task in ["margin", "counts"]):
                        continue
                    old = z[ref + "_" + task][m]
                    new = z[key + "_" + task][m]
                    w = np.ones(len(frame)) / len(frame)
                    if task == "win":
                        w = weights(frame)
                        old = (old - frame.win.to_numpy()) ** 2
                        new = (new - frame.win.to_numpy()) ** 2
                    gain = old - new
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
                            gain=w @ gain,
                            **compare(frame, gain, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "braidrate.csv", index=False)
    print(
        df.query(
            "scope=='all' and (("
            "split=='strict' and ref in ['ordered','attack','direct']) or (task=='win' and ref=='ordered'))"
        )[["split", "ref", "model", "task", "base", "score", "gain", "series_low", "series_high"]]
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

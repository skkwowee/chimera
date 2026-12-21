"""From a fresh injury to paired casualties and win probability.

Only the two players need be alive at the prediction tick. Compare
conditional and independent loss probabilities. Training a second-stage
round model uses observed losses inside the training fold. At test time
integrate all four possible paths. Test loss labels never enter features.
One row per injury. Run with --split NAME to prepare a single fold bank.
No arguments rebuild every split. --score summarizes local banks.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from ripplegrid16 import read
from volleyfirst16 import folds

SPLITS = ["strict", "maps", "teams", "extra"]


def designs(t):
    state = np.c_[t["state"], t["local"]]
    micro = np.c_[t["history"][:, 3:14], t["history"][:, 18:29], t["history"][:, 33:], t["action"], t["utility"]]
    return dict(state=state, raw=np.c_[state, micro], direct=np.c_[state, 0.24 * micro])


def pred(x, y, a, b, c=0.08):
    return fitlog(x[a], y[a], c).predict_proba(x[b])[:, 1]


def paired(x, loss, a, b):
    v, s = loss.T
    p = pred(x, v, a, b)
    q, r = [pred(x, s, a & (v == k), b) for k in [False, True]]
    return np.c_[(1 - p) * (1 - q), p * (1 - r), (1 - p) * q, p * r]


def independent(joint):
    p, q = joint[:, 1] + joint[:, 3], joint[:, 2] + joint[:, 3]
    return np.c_[(1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q]


def payoff(x, y, count, loss, a, b):
    def encode(mask, z):
        left = count[mask] - z
        margin = left[:, 0] - left[:, 1]
        balance = margin * 5 / left.sum(1).clip(min=1)
        return np.c_[x[mask], z * 2, left == 1, (left == 0) * 4, balance, (z[:, 0] * z[:, 1])]

    m = fitlog(encode(a, loss[a]), y[a], 0.08)
    return np.stack(
        [m.predict_proba(encode(b, np.broadcast_to([k % 2, k // 2], (b.sum(), 2))))[:, 1] for k in range(4)], 1
    )


def bank(split):
    return OUT / f"ripplepath-{split}-local.npz"


def fit(split, d, n, t):
    r = t["r"]
    y = t["win"]
    use, groups = folds(d, r, n, split)
    form = designs(t)
    loss = t["pair"] <= 64
    arrays = {name: np.full(len(r), np.nan) for name in form}
    for name in ["joint", "coarse", "state_value", "direct_value"]:
        arrays[name] = np.full((len(r), 4), np.nan)
    for m, (a, b) in enumerate(groups):
        assert not np.isfinite(arrays["state"][b]).any()
        for k, x in form.items():
            arrays[k][b] = pred(x, y, a, b)
        for key, formkey in [("joint", "raw"), ("coarse", "state")]:
            arrays[key][b] = paired(form[formkey], loss, a, b)
        for key in ["state", "direct"]:
            arrays[key + "_value"][b] = payoff(form[key], y, t["count"], loss, a, b)
        if m % 20 == 0:
            print(split, m, len(groups), flush=True)
    for p in arrays.values():
        np.testing.assert_array_equal(np.isfinite(p), np.broadcast_to(use.reshape(-1, *([1] * (p.ndim - 1))), p.shape))
    np.savez(bank(split), r=r, tick=t["tick"], use=use, **arrays)


def load(split, t):
    with np.load(bank(split)) as f:
        z = dict(f)
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(t[k], z[k])
    return z


def report(rows, d, r, split, task, target, predictions, tests):
    def err(p):
        difference = (p - target) ** 2
        return difference if p.ndim == 1 else difference.sum(1)

    for ref, name in tests:
        old, new = err(predictions[ref]), err(predictions[name])
        assert np.isfinite(old + new).all()
        w = np.full(len(r), 1 / len(r))
        rows.append(
            dict(
                split=split,
                task=task,
                ref=ref,
                model=name,
                n=len(r),
                base=old.mean(),
                brier=new.mean(),
                gain=(old - new).mean(),
                **compare(d.iloc[r], old - new, w),
            )
        )


def score(d, t):
    rows = []
    for split in SPLITS:
        bank = load(split, t)
        use = bank["use"]
        r = t["r"][use]
        z = {k: v[use] for k, v in bank.items()}
        y = t["win"][use]
        loss = t["pair"][use] <= 64
        truth = np.eye(4)[loss @ np.array([1, 2])]
        z["marginal"] = independent(z["joint"])
        for k in ["coarse", "joint", "marginal"]:
            np.testing.assert_allclose(z[k].sum(1), 1)
            z[k + "_win"] = (z[k] * z["state_value"]).sum(1)
        z["mixed"] = (z["joint"] * z["direct_value"]).sum(1)
        report(rows, d, r, split, "loss", truth, z, [("coarse", "joint"), ("marginal", "joint")])
        for k, name in enumerate(["injured", "shooter", "both"]):
            f = {
                key: p[:, k + 1] + (p[:, 3] if k < 2 else 0)
                for key, p in z.items()
                if key in ["coarse", "joint", "marginal"]
            }
            report(rows, d, r, split, name, loss[:, k] if k < 2 else loss.all(1), f, [("coarse", "joint")])
        report(
            rows,
            d,
            r,
            split,
            "win",
            y,
            z,
            [
                ("state", "raw"),
                ("state", "direct"),
                ("state", "joint_win"),
                ("direct", "joint_win"),
                ("direct", "mixed"),
                ("coarse_win", "joint_win"),
                ("marginal_win", "joint_win"),
            ],
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ripplepath.csv", index=False)
    print(
        df.query("split=='strict'")[["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    if args.split:
        fit(args.split, d, n, t)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, d, n, t)
    score(d, t)


if __name__ == "__main__":
    main()

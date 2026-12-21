"""Conditional subset models evaluated without selecting the true count.

For each team mix exact potential casualty sets separately at plant or
continued preplant, using the same joint endpoint and count forecasts.
The path model restricts each set to include forecast early losses when
the plant is not already complete by five seconds. A control makes the
same restriction with the surviving slots permuted. The joint Brier is
the average over teams of the sum of squared errors across two endpoints
and 32 sets, plus two no-plant round ends. Player events require reaching
one of the two checkpoints. Terminal predictions unchanged. No selection
of a future endpoint until scoring.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from replymix16 import load
from rostergrid16 import CHOICE, K, grid, target
from rosterpath16 import INCLUDE, SETS
from volleyfirst16 import folds


def force(q, joint):
    # Unconditioned scores q are normalized separately within each size.
    out = np.zeros((*joint.shape[:3], 32))
    for k in range(5):
        columns = k == K
        matrix = INCLUDE[:, columns].astype(float)
        p = q[:, :, columns]
        normal = p @ matrix.T
        raw = joint[:, :, :, k]
        assert not ((raw > 0) & (normal[:, None] <= 0)).any()
        v = raw / normal[:, None].clip(min=1e-60)
        out[:, :, :, columns] = (v @ matrix) * p[:, None]
    return out


def free(q, total):
    return total[:, :, :, K] * q[:, None]


def permute(g, use, pm):
    actual = np.where(g["before"][use] > 0, g["peer"][use], np.arange(5))
    mask = (CHOICE[SETS][None, None] * 2 ** actual[:, :, None]).sum(3).astype(int)
    ix = np.searchsorted(SETS, mask)
    np.testing.assert_array_equal(np.sort(ix, axis=2), np.broadcast_to(np.arange(len(SETS)), ix.shape))
    return np.take_along_axis(pm, ix[:, None, :, None, :], axis=4)


def models(split, g, use):
    r = g["r"][use]
    bank = load("rosterpick", split, r)
    pm = load("rosterpath", split, r)["joint"]
    total = np.pad(pm.sum(4), ((0, 0), (0, 0), (0, 0), (0, 1)))
    v = bank["full"]
    out = dict(
        path=force(v, pm),
        subset=free(v, total),
        uniform=free(bank["random"], total),
        shuffled=free(bank["wrong"], total),
        wrong=force(v, permute(g, use, pm)),
    )
    out["anchor"] = np.stack([bank["live"], bank["plant"]], axis=1) * total[:, :, :, K]
    if split == "strict":
        for kind in ["place", "view", "single", "lag"]:
            q = load("roster" + kind, split, r)[kind]
            out[kind] = free(q, total)
    for p in out.values():
        np.testing.assert_allclose(p @ np.eye(6)[K], total, atol=1e-9)
    return out


def grade(frame, bank, truth, valid, term, y, pairs, split, keep):
    end = (~valid[:, None]) * np.eye(2)[y.astype(int)]
    lost = truth.sum(1) @ CHOICE
    errors = {}
    for k, p in bank.items():
        joint = ((p - truth) ** 2).sum((1, 2, 3)) / 2 + ((term - end) ** 2).sum(1)
        player = ((p.sum(1) @ CHOICE - lost) ** 2).sum((1, 2))
        errors[k] = dict(joint=joint, player=player)
    rows = []
    for task in ["joint", "player"]:
        den = np.ones(len(frame)) if task == "joint" else keep
        w = den / den.sum()
        for model, ref in pairs:
            base = errors[ref][task] / den
            brier = errors[model][task] / den
            gain = base - brier
            rows.append(
                dict(
                    task=task,
                    split=split,
                    model=model,
                    ref=ref,
                    n=len(w),
                    base=w @ base,
                    brier=w @ brier,
                    gain=w @ gain,
                    **compare(frame, gain, w),
                )
            )
    return rows


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    z = labels()
    g = grid()
    t = read()
    r = z["r"]
    for obj in [g, t]:
        np.testing.assert_array_equal(obj["r"], r)
    code, _ = target(z)
    actual = (
        np.eye(32)[code][:, None]
        * np.eye(2)[z["plant"].astype(int)][:, :, None, None]
        * z["valid"][:, None, None, None]
    )
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, len(dev), split)
        ix = r[use]
        out = models(split, g, use)
        term = load("tandemgrid", split, ix)["term"]
        np.testing.assert_allclose(out["path"].sum((1, 3)) + term.sum(1)[:, None], 1, atol=1e-6)
        pairs = [("path", k) for k in ["subset", "uniform", "anchor", "wrong"]]
        pairs.extend([("subset", k) for k in out if k not in ("path", "subset", "wrong")])
        ok = ~z["cont"][use] | z["valid"][use]
        keep = z["before"][use].sum(1)
        rows.extend(
            grade(
                d.iloc[ix[ok]],
                {k: v[ok] for k, v in out.items()},
                actual[use][ok],
                z["valid"][use][ok],
                term[ok],
                t["win"][use][ok],
                pairs,
                split,
                keep[ok],
            )
        )
        np.savez(
            OUT / f"rosterjoint-{split}-local.npz",
            r=ix,
            **{k: out[k] for k in ["path", "subset", "wrong", "anchor", "uniform"]},
        )
        if split == "strict":
            print("strict", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rosterjoint.csv", index=False)
    print(df.query("split=='strict' and task=='player'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()

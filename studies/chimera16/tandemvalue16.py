"""Score the checkpoint and the ultimate T round victory separately.

Tactical labels combine two possible endpoints times 25 possible
loss counts and the two no-plant round finishes. Zero columns for
impossible losses are harmless. For a coarser three-way forecast take
the leader by surviving players, a tie, or the actual winning side for
an early no-plant finish. Missing future rosters affect tactical scoring
only. All value models use every held preplant clock, averaging the
same cached payoff over alternative joint distributions.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from anchorvalue16 import LOSS, mass
from breachvalue16 import verdict
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from volleyfirst16 import folds


def models(split, r, n):
    flow = load("tandemflow", split, r)
    raw = load("tandemgrid", split, r)
    p = load("anchorloss", split, r)["full"]
    end = raw["term"]
    branch = raw["full"].reshape(len(r), 2, 24).sum(2)
    base = load("anchorvalue", split, r)
    out = {k: flow[k] for k in ("full", "separate", "conditional", "product", "t_first")}
    out["direct"] = load("tandemdirect", split, r)["direct"]
    out["players"] = np.stack([mass(p[:, k], n) for k in range(2)], axis=1) * branch[:, :, None]
    for v in out.values():
        np.testing.assert_allclose(v.sum(2), branch, atol=1e-7)
        assert not (v < 0).any()
        assert not (v.sum(1) * (n[:, None] <= LOSS).any(2)).any()
    np.testing.assert_allclose((base["q"] * out["players"]).sum((1, 2)) + end[:, 1], base["full"], atol=1e-7)
    return out, base["q"], end


def tactical(n, bank, end):
    balance = n[:, None] - LOSS
    delta = balance[:, :, 0] - balance[:, :, 1]
    lead = np.eye(3)[1 + np.sign(delta)]
    # Index 0 means CT lead and index 2 means T lead.
    result = {}
    for k, p in bank.items():
        total = p.sum(1)
        sides = (total[:, :, None] * lead).sum(1)
        sides[:, [0, 2]] += end
        result[k] = dict(
            joint=np.c_[p.reshape(len(p), 72), end],
            advantage=sides,
            both=total[:, LOSS.min(1) > 0].sum(1, keepdims=True),
            collapse=total[:, (LOSS.max(1) >= 2) & (LOSS.min(1) == 0)].sum(1, keepdims=True),
        )
    return result


def truth(z, idx, y):
    n = group(z["before"][idx])
    loss = n - group(z["alive"][idx])
    valid = z["valid"][idx]
    use = valid | ~z["cont"][idx]
    code = 36 * z["plant"][idx].astype(int) + 6 * loss[:, 0] + loss[:, 1]
    p = np.eye(72)[code].reshape(-1, 2, 36) * valid[:, None, None]
    end = np.eye(2)[y.astype(int)] * (~valid[:, None])
    return tactical(n, dict(label=p), end)["label"], use


def assess(frame, y, keep, pred, pairs, split):
    rows = []
    sub = frame.iloc[keep]
    w = np.full(len(sub), 1 / len(sub))
    for task in y:
        out = {k: v[task][keep] for k, v in pred.items()}
        target = y[task][keep]
        err = {k: ((p - target) ** 2).sum(1) for k, p in out.items()}
        for name, ref in pairs:
            gain = err[ref] - err[name]
            rows.append(
                dict(
                    task=task,
                    split=split,
                    model=name,
                    ref=ref,
                    n=len(w),
                    base=w @ err[ref],
                    brier=w @ err[name],
                    gain=w @ gain,
                    rate=target[:, 0].mean(),
                    forecast=out[name][:, 0].mean(),
                    **compare(sub, gain, w),
                )
            )
    return rows


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    z = labels()
    t = read()
    r = z["r"]
    np.testing.assert_array_equal(r, t["r"])
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, len(dev), split)
        ix = r[use]
        frame = d.iloc[ix]
        n = group(z["before"][use])
        y = t["win"][use]
        bank, pay, end = models(split, ix, n)
        target, ok = truth(z, use, y)
        pred = tactical(n, bank, end)
        pairs = [("full", k) for k in bank if k != "full"]
        rows.extend(assess(frame, target, ok, pred, pairs, split))
        old = load("passagevalue", split, ix)
        win = {k: end[:, 1] + (pay * p).sum((1, 2)) for k, p in bank.items()}
        win.update(state=old["state"], previous=old["full"], blend=0.5 * (win["full"] + old["full"]))
        assert all(((v > 0) & (v < 1)).all() for v in win.values())
        comp = pairs + [("full", "previous"), ("full", "state"), ("blend", "previous")]
        rows.extend(score(frame, y, win, comp, split))
        if split in ("maps", "teams"):
            for rec in verdict(dev, split, ix, win, comp):
                rows.append(dict(task="benchmark", **rec))
        np.savez(OUT / f"tandemvalue-{split}-local.npz", r=ix, **win)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tandemvalue.csv", index=False)
    print(
        df.query("split=='strict' and ref in ('direct','product','players','previous')")
        .iloc[:, :8]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

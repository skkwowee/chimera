"""Assess the extra equipment and movement blocks and their transfer to Oak.

'New' substitutes Pine for both Oak networks, 'pair' averages the old
and new neural laws first, and 'checked' also applies the team equipment
adjustment from Pineearly, always enforcing joint probability bounds.
'Wait' omits the adjustment at ten seconds. This last comparison follows
inspection of early results. All panels are development and can overlap.
Positive gain favors model. Bootstrap intervals resample whole series
with the predictions held fixed and do not account for model selection.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN, joint
from oakmix16 import reconcile
from oaknet16 import path as oldpath
from oaknet16 import read
from order16 import weights
from pinegrid16 import FILE
from pinenet16 import MAIN, SPLITS, TEST, path
from scipy.special import expit, logit
from tidetail16 import intervals


def compare(rows, split, policy, scope, task, frame, bank, tests, mask):
    if not mask.any():
        return
    view = frame[mask]
    w = weights(view) if policy == "review" else np.ones(len(view)) / len(view)
    delta = np.stack([(bank[a] - bank[b])[mask] for a, b in tests], axis=1)
    ci = intervals(view, w, delta)
    for j, (a, b) in enumerate(tests):
        rows.append(
            dict(
                split=split,
                policy=policy,
                scope=scope,
                task=task,
                ref=a,
                model=b,
                n=len(view),
                base=w @ bank[a][mask],
                score=w @ bank[b][mask],
                gain=w @ delta[:, j],
                **{k: v[j] for k, v in ci.items()},
            )
        )


def add(value, old, new):
    def odds(p):
        return logit((p @ WIN).clip(1e-7, 1 - 1e-7))

    flow = value @ LINK
    conditional = value[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
    return joint(flow, conditional, expit(odds(value) + odds(new) - odds(old)))


def loss(p, y):
    return dict(
        resolution=np.square((p - y) @ LINK).sum(1),
        win=((p - y) @ WIN) ** 2,
        plant=((p - y) @ LINK[:, 1]) ** 2,
        joint=np.square(p - y).sum(1),
    )


def study(z, d, split, rows):
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    y = np.eye(6)[z["target"][use]]
    df = d.iloc[r].reset_index(drop=True)
    known = z["known"][use]
    live = z["live"][use]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"][use], r)
        jump = f["severe"][use]
    models = MAIN + (TEST if split == "strict" else ())
    bank = {}
    cond = {}
    for k in models + ("oak", "oakround"):
        source = oldpath(split, "joint" if k == "oak" else "round") if k in ("oak", "oakround") else path(split, k)
        with np.load(source) as f:
            np.testing.assert_array_equal(r, f["r"])
            direct = f["direct"].astype(float)
            if k == "pure":
                bank[k] = loss(direct, y)
                cond[k] = direct
                continue
            q = f["chain"].astype(float).sum(1)
            a = f["actor"].astype(float)
            s = f["cross"].astype(float)
        cond[k] = q
        cond["direct_" + k] = direct
        bank[k] = loss(q, y)
        bank["direct_" + k] = loss(direct, y)
        bank[k]["site"] = np.square(s.sum(1) - np.eye(7)[z["site"][use]]).sum(1)
        bank[k]["fight"] = np.square(s.sum(2) - np.eye(5)[z["fight"][use]]).sum(1)
        diff = np.square(a - z["aux"][use])
        for j, name in enumerate(("close", "death", "opener", "trade")):
            bank[k][name] = diff[:, :, j].sum(1) / live.sum(1)
        bank[k]["jump"] = (diff[:, :, 0] * jump).sum(1) / jump.sum(1).clip(min=1)
    controls = ["oak", "strip", *(TEST if split == "strict" else ())]
    for task in bank["joint"]:
        scores = {k: v[task] for k, v in bank.items() if task in v}
        tests = [(k, "joint") for k in controls] + [("oakround", "round")]
        if task in bank["pure"]:
            tests += [("pure", "joint"), ("direct_joint", "joint"), ("direct_round", "round")]
        mask = known if task in ("site", "close", "jump") else r >= 0
        if task == "jump":
            mask = mask & jump.any(1)
        compare(rows, split, "review", "network", task, df, scores, tests, mask)
    pine = 0.5 * (cond["joint"] + cond["round"])
    oak = 0.5 * (cond["oak"] + cond["oakround"])
    direct = 0.5 * (cond["direct_joint"] + cond["direct_round"])
    for policy in ("review", "clock"):
        with np.load(OUT / f"oakearly-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            base = f["both"]
        with np.load(OUT / f"pineearly-{split}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            q = {k: f[k] for k in ("pool", "full", "half_full", "half_peer", "half_owner")}
        np.testing.assert_allclose(reconcile(base, oak), q["pool"], atol=1e-7)
        q["new"] = reconcile(base, pine)
        q["pair"] = reconcile(base, 0.5 * (pine + oak))
        q["direct"] = reconcile(base, 0.5 * (direct + oak))
        q["checked"] = add(q["pair"], q["pool"], q["full"])
        late = df.seconds.to_numpy() > 10
        for tag in ("half_full", "half_peer", "half_owner"):
            new = np.where(late[:, None], q[tag], q["pool"])
            q["wait_" + tag] = new
            q["pair_" + tag] = add(q["pair"], q["pool"], new)
        for p in q.values():
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
            assert p.min() >= -1e-7 and p[z["left"][use] <= 15, :2].max() < 1e-7
        np.savez(OUT / f"pinescore-{split}-{policy}-local.npz", r=r, **q)
        labels = {k: loss(p, y) for k, p in q.items()}
        tests = [("pool", k) for k in ("full", "new", "pair", "checked", "wait_half_full", "pair_half_full")]
        tests.extend(
            [
                ("direct", "pair"),
                ("pair", "checked"),
                ("full", "checked"),
                ("wait_half_full", "pair_half_full"),
                ("pair_half_peer", "pair_half_full"),
                ("pair_half_owner", "pair_half_full"),
            ]
        )
        for task in labels["pool"]:
            scores = {k: v[task] for k, v in labels.items()}
            compare(rows, split, policy, "all", task, df, scores, tests, r >= 0)
            if task in ("win", "resolution"):
                for name, mask in [
                    ("first", ~df.duplicated(["series", "demo", "round"]).to_numpy()),
                    ("early", df.seconds.to_numpy() <= 30),
                    ("later", df.seconds.to_numpy() > 30),
                ]:
                    compare(rows, split, policy, name, task, df, scores, tests[:6], mask)


def main():
    d = development()[0]
    z = read()
    rows = []
    for split in SPLITS:
        study(z, d, split, rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pinescore.csv", index=False, float_format="%.10f")
    print(
        out.query("split=='strict' and scope=='all' and policy=='review' and task in ['win','resolution']")
        .iloc[:, :14]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

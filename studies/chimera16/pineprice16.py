"""Is a death more costly when a specific player holds scarce equipment?

Fit a conditional win regression on five-second training outcomes. The
held forecast sums over both time windows, all 50 possible opening pairs
and seven joint reply and survival outcomes, plus no unique gun opener.
Relative features compare an actor to the other surviving members of
their side at the pause, using the mean including that actor. Role
features have separate effects for victims, surviving shooters and
shooters who die. No future identity or outcome enters a forecast.
Assign a teammate's inventory or a teammate's full role to each actor
to test the association. The swapped roles change no branch mass.

Conditional diagnostics use the actual future to audit attribution.
They never enter a forecast or tune the outer fits. Possible firing,
sight and step cues are spectator estimates. Development only.
"""

import argparse

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from keelearly16 import solve
from keelnet16 import DIED, scheme
from keelpay16 import marks, sample
from larchearly16 import WIN
from larchnet16 import path as response
from marshmix16 import norm
from northnet16 import path as opening
from northprior16 import path as prior
from oaknet16 import read
from order16 import weights
from pineearly16 import read_pine
from pinegrid16 import FILE as EXTRA
from scipy.special import expit, logit
from tidetail16 import intervals


def path(split):
    return OUT / f"pineprice-{split}-local.npz"


def state(z):
    r, items = read_pine()
    np.testing.assert_array_equal(r, z["r"])
    n = len(r)
    live = z["live"]
    with np.load(EXTRA) as f:
        kit = f["stock"]
        hand = f["hand"]
        step = f["safe"]
        x = f["value"].astype(float)
    count = live.reshape(n, 2, 5).sum(2)

    def total(q):
        return q.reshape(n, 2, 5).sum(2)

    def side(q):
        return np.repeat(total(q), 5, 1)

    main = items[:, :, 2:9].sum(2)
    awp = items[:, :, 4]
    rifle = items[:, :, [2, 3, 5]].sum(2)
    defuser = items[:, :, 0]
    supply = kit[:, :, 4]
    alone = (side(main) == 1) * main
    critical = (side(defuser) == 1) * defuser
    equipment = np.stack([main, rifle, awp, defuser, critical, supply / 3, alone, kit[:, :, 0], kit[:, :, 1]], 2)
    fields = [main, rifle, awp, defuser, supply / 3, kit[:, :, 0], kit[:, :, 1], hand[:, :, 8]]
    x = np.c_[x, *[total(u) for u in fields]]
    near = np.exp(-z["near"] / 800)
    exposed = z["action"][:, :, [0, 4, 6]].sum(2) > 0
    move = step[:, :, 0]
    role = np.stack(
        [
            z["carrier"] * 2,
            near,
            near * move,
            exposed,
            exposed * move,
            hand[:, :, 14],
            z["base"][:, :, 8],
            z["base"][:, :, 10],
            z["crowd"][:, :, 0],
            z["base"][:, :, 13],
        ],
        2,
    )
    natural = np.concatenate([role, equipment], 2) * live[:, :, None]
    mean = natural.reshape(n, 2, 5, -1).sum(2) / count[:, :, None]
    relative = (natural - np.repeat(mean, 5, 1)) * live[:, :, None]
    np.testing.assert_allclose(relative.reshape(n, 2, 5, -1).sum(2), 0, atol=2.0e-6)
    a = np.arange(n)[:, None]
    peer = rotate(live)
    swap = relative[a, peer] * live[:, :, None]
    block = role.shape[2]
    return (
        x,
        dict(
            actor=relative,
            peer=swap,
            gear=np.concatenate([relative[:, :, :block], swap[:, :, block:]], 2),
            tactics=np.concatenate([swap[:, :, :block], relative[:, :, block:]], 2),
            average=relative * 0,
        ),
        alone,
        critical,
    )


def mass(split, r):
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        p = f["edge_blend"]
    with np.load(opening(split, "quiet")) as f:
        np.testing.assert_array_equal(r, f["r"])
        time = f["p260"].astype(float).reshape(len(r), 2, -1).sum(2, keepdims=True)
    with np.load(response(split, "linked")) as f:
        np.testing.assert_array_equal(r, f["r"])
        edges = 0.5 * (p + norm(p, 2) * time)
        joint = f["cond"].astype(float) * edges[:, :, :, None]
    rest = 1 - joint.sum((1, 2, 3))
    assert rest.min() > -1.0e-6
    return joint, rest


def fit(split):
    d = development()[0]
    z = read()
    g, code, group = sample(d)
    x, bank, alone, kit = state(z)
    marks0 = marks()["full"]
    open0 = g["pos"][:, 0]
    ok = open0 < 50
    a = np.arange(len(code))
    side = np.where(I < 5, 1.0, -1.0)
    slot = np.minimum(open0, 49)
    fell = DIED[(code - 1) % 7].astype(bool)
    xi = bank["actor"]
    who = xi[a, I[slot]]
    role = np.c_[xi[a, J[slot]], who * (~fell)[:, None], who * fell[:, None]] * (ok * side[slot])[:, None]
    with np.load(FILE) as f:
        train, test = f[split + "_train"], f[split + "_test"]
    use = test.any(0)
    w = scheme(group, train, test, "round")
    y = z["target"] % 2
    xt = np.c_[x, marks0[code]]
    full = np.c_[xt, role]
    co = np.empty((use.sum(), full.shape[1] + 1))
    baseline = np.empty((use.sum(), xt.shape[1] + 1))
    direct = np.empty(use.sum())
    for i, (u, v) in enumerate(zip(train, test, strict=True)):

        def learn(design, u=u, i=i):
            return solve(design[u], y[u], w[i, u].astype(float), 35)

        co[v[use]] = learn(full)
        baseline[v[use]] = learn(xt)
        beta = learn(x)
        direct[v[use]] = expit(x[v] @ beta[:-1] + beta[-1])
    r = z["r"][use]
    q, none = mass(split, r)
    b = x.shape[1]
    c = xt.shape[1]

    def common(beta):
        return ((x[use] * beta[:, :b]).sum(1) + beta[:, -1])[:, None] + beta[:, b:c] @ marks0.T

    law = np.c_[none, q.reshape(len(r), 2, 2, 25, 7).sum(3).reshape(len(r), 28)]
    np.testing.assert_allclose(law.sum(1), 1.0, atol=1.0e-7)
    base = expit(common(baseline))
    out = dict(
        r=r,
        direct=direct,
        branch=(base * law).sum(1),
        check_branch=base[np.arange(len(r)), code[use]],
        opening=ok[use],
        scarce=(ok & ((alone[a, J[slot]] + kit[a, J[slot]]) > 0))[use],
    )
    prior0 = common(co)
    for k, features in bank.items():
        effect = features[use] @ co[:, c:-1].reshape(len(r), 3, -1).transpose(0, 2, 1)
        result = none * expit(prior0[:, 0])
        counter = prior0[np.arange(len(r)), code[use]]
        loc = np.arange(len(r))
        s = slot[use]
        value = effect[loc, J[s], 0] + effect[loc, I[s], 1 + fell[use]]
        out["check_" + k] = expit(counter + value * ok[use] * side[s])
        for start in range(0, len(r), 768):
            ix = slice(start, start + 768)
            v = effect[ix]
            val = prior0[ix, 1:].reshape(len(v), 2, 2, 7)
            impact = v[:, J, 0, None] + v[:, I, :][:, :, 1 + DIED]
            logits = val[:, :, I // 5, :] + impact[:, None] * side[None, None, :, None]
            result[ix] += (q[ix] * expit(logits)).sum((1, 2, 3))
        out[k] = result
    np.testing.assert_allclose(out["average"], (law * expit(prior0)).sum(1), atol=1e-7)
    with np.load(OUT / f"oakmix-{split}-review-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        oak = f["pool"] @ WIN
    out["oak"] = oak
    for k in ("actor", "peer", "average", "branch"):
        out["delta_" + k] = expit(logit(oak.clip(1e-7, 1 - 1e-7)) + 0.5 * (logit(out[k]) - logit(direct)))
    for v in out.values():
        assert np.isfinite(v).all()
    np.savez(path(split), **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            p = dict(f)
        frame = d.iloc[p["r"]]
        for scope, mask in dict(all=p["r"] >= 0, opening=p["opening"], scarce=p["scarce"]).items():
            table = frame[mask]
            w = weights(table)
            truth = table.win.to_numpy()
            pairs = [(k, "actor") for k in ("peer", "gear", "tactics", "average", "branch")]
            if scope == "all":
                pairs += [
                    ("direct", "branch"),
                    ("direct", "actor"),
                    ("oak", "delta_actor"),
                    ("oak", "delta_branch"),
                    ("delta_peer", "delta_actor"),
                    ("delta_average", "delta_actor"),
                ]
            else:
                pairs = [("check_" + a, "check_" + b) for a, b in pairs]

            def loss(k, mask=mask, truth=truth, p=p):
                return np.square(p[k][mask] - truth)

            diff = np.stack([loss(a) - loss(b) for a, b in pairs], 1)
            ci = intervals(table, w, diff)
            for j, (a, b) in enumerate(pairs):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=a,
                        model=b,
                        n=len(table),
                        base=w @ loss(a),
                        score=w @ loss(b),
                        gain=w @ diff[:, j],
                        **{k: v[j] for k, v in ci.items()},
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "pineprice.csv", index=False, float_format="%.10f")
    print(t.query("split=='strict'").iloc[:, :12].round(7).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.split:
        fit(args.split)
    else:
        if not args.score:
            for split in SPLITS:
                fit(split)
        score()

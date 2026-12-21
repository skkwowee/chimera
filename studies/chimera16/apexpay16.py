"""What is a matched fight worth after also counting the killer's death?

Preplant development snapshots only. Pairings mean each player was the
other's first opposing firearm damage link within three seconds. At +5s
from the same pause, each member is alive, dead to that opponent, or dead
elsewhere. This includes non-firearm deaths and round-end censoring.

For a legal assignment assume different pairs' terminal states are
conditionally independent. Within a pair retain the joint nine-state
model averaged over both possible first damagers. Sum over every legal
assignment by polynomial dynamic programming, marking each CT as used
once. No casualty is counted twice. The terminal model does not reconstruct
who outside the pair intervened or enforce a global sequence of kills.
Unmatched players can die too. Their deaths are left to the continuation.

Fit the same preplant state and folds as prismpay, adding branch features
of observed training casualties among matched players. At prediction time
average the conditional T win over the held law. Only labels and training
use realized matches or casualties. Scores are associations, not effects
of intervening. Clock weights balance rounds and series. Uncertainty
uses fixed held estimates with resampling by series and by event.

The 'paired' refit retains only deaths credited to the matched opponent.
The 'without' refit additionally keeps deaths elsewhere unless it was
the matched killer who died. The 'omit_' controls make the same changes
to the held law only, with the full pricing slopes fixed. 'Product'
retains conditional death marginals but breaks dependence within each
pair. 'Reverse' transposes the two count axes as a deliberately infeasible
sign placebo. 'Wrong' rotates only the allied support target.

The identity sensitivity integrates the 1,024 masks, including current
equipment, health and role of each casualty. The swap control relabels
these values among living teammates. Correction models add half the
difference of two held forecasts to pressure. Mix uses terminal minus
direct, upgrade uses terminal minus lattice, follow uses terminal minus
without, cover uses terminal minus wrong, credit uses terminal minus
paired. The follow-up risk subgroups are exploratory and defined by the
expected excess deaths of one side's matched killers (not a probability).
Everyone uses held predictors. No thresholds use realized outcomes.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from latticebalance16 import dest
from latticekill16 import OTHER, SELF, cache, targets
from leanforce16 import models
from order16 import weights
from pressmatch16 import compare
from prismbalance16 import path as prior_path
from prismmatch16 import read
from scipy.special import expit
from strandcount16 import branch_fields
from strandfit16 import SPLITS
from strandgrid16 import grid
from volleyfirst16 import folds

T, C = np.indices((6, 6))
# Status index is (T dies) * 2 + CT dies.
LABEL = {
    "all": 2 * (SELF > 0) + (OTHER > 0),
    "paired": 2 * (SELF == 1) + (OTHER == 1),
    "without": 2 * ((SELF > 0) & ~((SELF == 2) & (OTHER == 1))) + ((OTHER > 0) & ~((OTHER == 2) & (SELF == 1))),
}
SIZE = np.array([int(m).bit_count() for m in range(32)])
STEPS = []
for slot in range(5):
    # Larger used sets first prevents a second transition for this T.
    for m in range(31, -1, -1):
        if SIZE[m] > slot:
            continue
        for j in range(5):
            if not m & (1 << j):
                STEPS.append((slot * 5 + j, m, m + (1 << j), SIZE[m] + 1))


def path(split):
    return OUT / f"apexpay-{split}-local.npz"


def state(y, end, rule):
    case = LABEL[rule][end]
    return (y * (case // 2)).sum(1), (y * (case % 2)).sum(1)


def counts(odds, q, marginal):
    # q[n,25,4], normalized conditional on the alternative pair forming.
    # Each coefficient marks T and CT losses out of the current matching.
    np.testing.assert_allclose(q.sum(2), 1, atol=1e-7)
    assert q.min() >= 0
    n = len(q)
    law = np.empty((n, 6, 6))
    for start in range(0, n, 384):
        u = slice(start, start + 384)
        coeff = np.ascontiguousarray((odds[u, :, None] * q[u]).transpose(1, 2, 0))
        f = np.zeros((32, 6, 6, coeff.shape[-1]))
        f[0, 0, 0] = 1.0
        for k, src, dst, width in STEPS:
            a = f[src, :width, :width]
            for v in range(4):
                lo, hi = divmod(v, 2)
                f[dst, lo : lo + width, hi : hi + width] += a * coeff[k, v]
        p = f.sum(0).transpose(2, 0, 1)
        law[u] = p / p.sum((1, 2), keepdims=True)
    np.testing.assert_allclose(law.sum((1, 2)), 1, atol=1e-12)
    for marker, bits in [(T, [2, 3]), (C, [1, 3])]:
        avg = (marginal * q[:, :, bits].sum(2)).sum(1)
        np.testing.assert_allclose((law * marker).sum((1, 2)), avg, atol=1e-8)
    return law


def inputs(split, r):
    b = read(split)
    np.testing.assert_array_equal(b["r"], r)
    with np.load(dest(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        marg = f["prob"]
        left = f["who"][:, :, None]
    with np.load(OUT / f"latticegate-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        new = np.exp(f["score"]) * b["valid"]
    with np.load(prior_path(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        old = f["prob"]
        np.testing.assert_allclose(f["who"], left[:, :, 0])
    with np.load(cache(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        a = f["ordered"].astype(float)
        w = f["wrong"].astype(float)

        def mixture(v, p):
            return p * v[:, 0] + (1 - p) * v[:, 1]

        q = dict(
            terminal=mixture(a, left),
            orderless=f["direct"].astype(float),
            wrong=mixture(w, left),
            inverted=mixture(a, 1 - left),
        )
    for x in q.values():
        x /= x.sum(2, keepdims=True)
    return q, (new, marg), (np.exp(b["joint"]) * b["valid"], old)


def laws(split, r):
    q, new, old = inputs(split, r)
    bank = {}
    for name, p in q.items():
        p = p @ np.eye(4)[LABEL["all"]]
        bank[name] = counts(new[0], p, new[1])
        if name == "terminal":
            bank["prior"] = counts(old[0], p, old[1])
            # Break within-pair death dependence only. Keep each
            # participant's own death probability in each pairing.
            u = p.reshape(len(p), 25, 2, 2)
            product = u.sum(2, keepdims=True) * u.sum(3, keepdims=True)
            bank["product"] = counts(new[0], product.reshape(p.shape), new[1])
        print(split, "count", name, flush=True)
    for rule in ("paired", "without"):
        p = q["terminal"] @ np.eye(4)[LABEL[rule]]
        bank[rule] = counts(new[0], p, new[1])
    bank["reverse"] = bank["terminal"].transpose(0, 2, 1)
    return bank


def lawpath(split):
    return OUT / f"apexpay-{split}-counts-local.npz"


def generate(split):
    with np.load(dest(split)) as f:
        r = f["r"]
    z = laws(split, r)
    np.savez(lawpath(split), r=r, **z)
    print(split, "done", flush=True)


def load_law(split, r):
    with np.load(lawpath(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        return {k: f[k] for k in f.files if k != "r"}


MASK = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
CELL = (MASK[:, :5].sum(1) * 6 + MASK[:, 5:].sum(1)).astype(int)


def person(odds, q):
    # Keep the full 10-bit casualty mask. Each CT has three states
    # (unmatched, paired alive, paired dead), the processed T prefix
    # needs just one bit per death. Marginalize the unmatched flags last.
    width = len(q)
    p = np.ascontiguousarray((odds[:, :, None] * q).transpose(1, 2, 0))
    f = np.zeros((3, 3, 3, 3, 3, 1, width))
    f[0, 0, 0, 0, 0, 0] = 1
    for i in range(5):
        h = 1 << i
        g = np.zeros((3, 3, 3, 3, 3, h * 2, width))
        g[..., :h, :] = f
        for j in range(5):
            a = np.moveaxis(f, 4 - j, 0)[0]
            b = np.moveaxis(g, 4 - j, 0)
            for k in range(4):
                lo = (k // 2) * h
                b[1 + k % 2, ..., lo : lo + h, :] += a * p[i * 5 + j, k]
        f = g
    for j in range(5):
        first, second, third = np.moveaxis(f, j, 0)
        f = np.stack([first + second, third], axis=j)
    result = f.reshape(1024, width).T
    return result / result.sum(1, keepdims=True)


def loss_law(split, r, reference):
    q, (odds, marg), _ = inputs(split, r)
    p = q["terminal"] @ np.eye(4)[LABEL["all"]]
    loss = np.empty((len(r), 1024))
    for start in range(0, len(r), 192):
        s = slice(start, start + 192)
        loss[s] = person(odds[s], p[s])
    np.testing.assert_allclose(loss @ np.eye(36)[CELL], reference.reshape(-1, 36), atol=1.0e-10)
    t = (marg * p[:, :, [2, 3]].sum(2)).reshape(-1, 5, 5).sum(2)
    c = (marg * p[:, :, [1, 3]].sum(2)).reshape(-1, 5, 5).sum(1)
    np.testing.assert_allclose(loss @ MASK, np.c_[t, c], atol=1.0e-8)
    return loss


def names(split):
    return OUT / f"apexpay-{split}-actors-local.npy"


def prepare(split):
    with np.load(dest(split)) as f:
        r = f["r"]
    total = load_law(split, r)["terminal"]
    prob = loss_law(split, r, total)
    np.save(names(split), prob)


def identity(split, r, use, groups, x, y, status, t, out, live):
    from gapfresh16 import rotate
    from strandvalue16 import actors

    # The observed loss mask below enters the training columns only.
    first, second = np.where(t["y"])
    end = t["end"][first, second]
    killed = np.zeros((len(r), 10), bool)
    killed[first, second // 5] = SELF[end] > 0
    killed[first, 5 + second % 5] = OTHER[end] > 0
    a, b = state(t["y"], t["end"], "all")
    np.testing.assert_array_equal(killed.reshape(-1, 2, 5).sum(2), np.c_[a, b])
    g = grid()
    np.testing.assert_array_equal(g["live"][r], live)
    values = actors(g)[r]
    peer = rotate(live)
    train = np.c_[x, status[np.arange(len(r)), a, b], np.einsum("nij,ni->nj", values, killed)]
    prob = np.load(names(split), mmap_mode="r")
    assert prob.shape == (use.sum(), 1024)
    for key in ("identity", "swap"):
        out[key] = np.zeros(use.sum())
    for tr, te in groups:
        m = fitlog(train[tr], y[tr])
        beta = m.coef_[0]
        width = x.shape[1]
        cut = width + status.shape[3]
        base = x[te] @ beta[:width] + m.intercept_[0]
        price = base[:, None] + status[te].reshape(-1, 36, status.shape[3]) @ beta[width:cut]
        offsets = values[te] @ beta[cut:]
        wrong = offsets[np.arange(len(base))[:, None], peer[te]]
        ix = np.flatnonzero(te[use])
        for key, v in (("identity", offsets), ("swap", wrong)):
            out[key][ix] = (expit(price[:, CELL] + v @ MASK.T) * prob[ix]).sum(1)
    out["identity_mix"] = (out["pressure"] + 0.5 * (out["identity"] - out["direct"])).clip(0, 1)
    out["identity_step"] = (out["pressure"] + 0.5 * (out["identity"] - out["terminal"])).clip(0, 1)


def fit(d, h, split, extend=False):
    t = targets()
    r = t["r"]
    y = d.win.to_numpy()[r]
    pre, raw, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    live = (h[r, -1, :, 5] > 0).reshape(len(r), 2, 5).sum(2)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    law = load_law(split, r[use])
    out = {}
    for source, names in [
        ("prismpay", dict(direct="direct", pressure="pressure", prism="joint", wide="wide")),
        ("latticepay", dict(lattice="joint", lattice_mix="blend")),
    ]:
        with np.load(OUT / f"{source}-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], r[use])
            out.update({k: z[v] for k, v in names.items()})
            if source == "latticepay":
                np.testing.assert_allclose(out["prism"], z["prior"], atol=1.0e-10)
    flat = np.stack([T, C, T * C, T >= 1, C >= 1, T - C, 2 * (T > C), 2 * (T < C)], 2)
    ix = np.arange(len(r))
    # Centring at no matched loss avoids duplicating the current
    # roster contrast already in the direct state.
    status = branch_fields(live[:, None, None], T, C)
    status -= status[:, :1, :1].copy()
    if extend:
        with np.load(path(split)) as f:
            np.testing.assert_array_equal(r[use], f["r"])
            out.update({k: f[k] for k in f.files if k != "r"})
        identity(split, r, use, groups, x, y, status, t, out, h[r, -1, :, 5] > 0)
        return r[use], out
    labels = {k: state(t["y"], t["end"], k) for k in LABEL}
    main = labels["all"]
    train = dict(terminal=status[ix, *main], plain=flat[main])
    for rule in ("paired", "without"):
        train[rule] = status[ix, *labels[rule]]
    seen = np.zeros(len(r), bool)
    for step, (tr, te) in enumerate(groups):
        assert not (tr & te).any() and not seen[te].any()
        seen[te] = True
        j = te[use]
        for k, u in train.items():
            model = fitlog(np.c_[x[tr], u[tr]], y[tr])
            beta = model.coef_[0]
            cut = x.shape[1]
            base = x[te] @ beta[:cut] + model.intercept_[0]
            effects = flat if k == "plain" else status[te]
            price = expit(base[:, None, None] + effects @ beta[cut:])

            def save(key, value, j=j):
                if key not in out:
                    out[key] = np.empty(use.sum())
                out[key][j] = value

            if k == "terminal":
                for name, q in law.items():
                    key = "omit_" + name if name in ("paired", "without") else name
                    save(key, (q[j] * price).sum((1, 2)))
                save("frozen", price[:, 0, 0])
            else:
                p = law["terminal" if k == "plain" else k]
                save(k, (p[j] * price).sum((1, 2)))
        if step % 25 == 0:
            print(split, step, flush=True)
    np.testing.assert_array_equal(seen, use)
    for k, v in out.items():
        assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), k
    for key, ref in (
        ("mix", "direct"),
        ("upgrade", "lattice"),
        ("follow", "without"),
        ("cover", "wrong"),
        ("credit", "paired"),
    ):
        out[key] = (out["pressure"] + 0.5 * (out["terminal"] - out[ref])).clip(0, 1)
    identity(split, r, use, groups, x, y, status, t, out, h[r, -1, :, 5] > 0)
    return r[use], out


def build(split, extend=False):
    d, h = development()[:2]
    r, out = fit(d, h, split, extend)
    frame = d.iloc[r]
    w = weights(frame)
    print(split, {k: round(w @ ((frame.win.to_numpy() - v) ** 2), 7) for k, v in out.items()}, flush=True)
    np.savez(path(split), r=r, **out)


def results(split, d, g, t):
    rows = []
    with np.load(path(split)) as z:
        out = dict(z)
    r = out.pop("r")
    idx = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][idx], r)
    law = load_law(split, r)
    obs = state(t["y"][idx], t["end"][idx], "all")
    true = np.eye(36)[6 * obs[0] + obs[1]]
    net = np.eye(11)[(5 + C - T).ravel()]
    frame = d.iloc[r]
    # Positive if more CT killers than T killers are forecast to die
    # elsewhere. Two matched killers can die in a single clock.
    extra = law["terminal"] - law["without"]
    tilt = (extra * (C - T)).sum((1, 2))
    follow = (extra * (C + T)).sum((1, 2))
    assert np.all(follow >= abs(tilt) - 1.0e-10)
    follow_true = state(t["y"][idx], t["end"][idx], "without")
    realized = (obs[1] - obs[0]) - (follow_true[1] - follow_true[0])
    pressure = out["pressure"]
    out["follow_shift"] = (pressure + 0.5 * (out["terminal"] - out["omit_without"])).clip(0, 1)
    groups = dict(
        all=r >= 0,
        ray=~g["hidden"][r],
        hidden=g["hidden"][r],
        unique=~t["tie"][idx],
        ct_risk=tilt >= 0.05,
        t_risk=tilt <= -0.05,
        one_sided=abs(tilt) >= 0.05,
    )
    for scope, mask in groups.items():
        f = frame.iloc[mask]
        w = weights(f)
        y = f.win.to_numpy()
        if scope in ("all", "ray", "hidden"):
            for task, projection in [("count", np.eye(36)), ("net", net)]:
                losses = {
                    k: (((p[mask].reshape(len(f), 36) - true[mask]) @ projection) ** 2).sum(1)
                    for k, p in law.items()
                    if k not in ("paired", "without")
                }
                for ref, a in losses.items():
                    if ref == "terminal":
                        continue
                    b = losses["terminal"]
                    from commitstrict16 import compare as delta

                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=ref,
                            model="terminal",
                            n=len(f),
                            base=w @ a,
                            brier=w @ b,
                            gain=w @ (a - b),
                            **delta(f, a - b, w),
                        )
                    )
        controls = [
            "direct",
            "pressure",
            "wide",
            "prism",
            "lattice",
            "inverted",
            "wrong",
            "prior",
            "product",
            "orderless",
            "plain",
            "paired",
            "without",
            "omit_paired",
            "omit_without",
            "reverse",
            "frozen",
        ]
        pairs = [(k, "terminal") for k in controls]
        pairs += [("pressure", k) for k in ("mix", "upgrade", "follow", "cover", "credit")]
        pairs += [("lattice_mix", "mix"), ("lattice", "plain"), ("pressure", "follow_shift")]
        pairs += [(k, "identity") for k in ("terminal", "swap", "lattice", "pressure", "direct")]
        pairs += [("pressure", "identity_mix"), ("pressure", "identity_step"), ("mix", "identity_mix")]
        if scope == "unique":
            pairs = [(ref, "terminal") for ref in ("direct", "lattice", "pressure", "without", "wrong")]
        if scope in ("ct_risk", "t_risk", "one_sided"):
            pairs = [(k, "terminal") for k in ("without", "omit_without", "wrong", "pressure")] + [
                ("pressure", "follow"),
                ("pressure", "follow_shift"),
            ]
        for ref, k in pairs:
            a, b = out[ref][mask], out[k][mask]
            metrics = compare(f, y, a, b, w)

            def nll(p, w=w, y=y):
                return -w @ np.log(np.where(y, p, 1 - p).clip(min=1e-7))

            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task="win",
                    ref=ref,
                    model=k,
                    move=w @ abs(a - b),
                    signed=w @ (b - a),
                    log_gain=nll(a) - nll(b),
                    bias=w @ (b - y),
                    expected_tilt=w @ tilt[mask],
                    observed_tilt=w @ realized[mask],
                    **metrics,
                )
            )
    return rows


def score():
    d = development()[0]
    g = grid()
    t = targets()
    table = pd.DataFrame([v for split in SPLITS for v in results(split, d, g, t)])
    table.to_csv(OUT / "apexpay.csv", index=False, float_format="%.11f")
    print(
        table.query("split=='strict' and scope=='all' and task=='win'")[
            ["ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    p.add_argument("--law", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--identity", action="store_true")
    args = p.parse_args()
    if args.split:
        if not (args.fit or args.identity):
            generate(args.split)
            prepare(args.split)
        if not args.law:
            build(args.split, args.identity)
    else:
        if not args.score:
            for k in SPLITS:
                generate(k)
                prepare(k)
                build(k)
        score()

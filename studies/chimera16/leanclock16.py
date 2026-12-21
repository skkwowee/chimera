"""Can C4 reach either site before time runs out? Development study.

At a drop, proxy objective travel by two legs via the release origin.
Actual ground location is unobserved. Outside these 5001 snapshots use
the live holder, or mark travel unknown. Budget uses a nominal speed of
220 distance units per second and a 3.2 second plant allowance. A sigmoid
transition allows for map, movement, drop and timing error. No real
outcome or eventual pickup is used for features or eligibility.

Apply presswin's fixed half-logit update to all 12396 core forecasts.
Controls include a teammate in place of the carrier, ignoring recovery,
shortening or lengthening the deadline, and giving both sites the same
total availability. All exploratory comparisons use existing development
splits. Positive gain means lower Brier.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development, folds, load_forecasts
from pressaudit16 import estimates, losses, metrics, weights
from presswin16 import design
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from tossvalue16 import paths


def journey(d, h):
    with np.load(OUT / "pressgrid-local.npz") as z:
        dist = z["dist"][:, :, -1, :, 0].astype(float)
        live = z["live"]
        c = z["carrier"]
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    held = c.any(1)
    at = np.arange(len(d))
    other = c[at[:, None], rotate(live)] & live
    np.testing.assert_array_equal(other.sum(1), held)
    length = (dist * c[:, None]).sum(2)
    alt = (dist * other[:, None]).sum(2)
    tab = pd.read_pickle(OUT / "groundclock-local.pkl")
    rows = tab.row.to_numpy()
    assert len(rows) == 5001 and not held[rows].any()
    origin = paths(d, rows, tab[["x", "y", "z"]].to_numpy())
    with np.load(OUT / "groundguard-local.npz") as z:
        np.testing.assert_array_equal(rows, z["ix"])
        access = z["route"][:, -1]
    reach = np.where(live[rows], access, np.inf).reshape(-1, 2, 5).min(2)
    assert np.isfinite(reach).all()
    length[rows] = origin + reach[:, 0, None]
    alt[rows] = length[rows]
    skip = length.copy()
    skip[rows] = origin
    known = held.copy()
    known[rows] = True
    race = np.zeros(len(d))
    race[rows] = np.tanh((reach[:, 0] - reach[:, 1]) / 600)
    assert np.isfinite(length).all()
    return dist, live, held, known, length, alt, skip, race


def build(d, h):
    pre, state, press = design(d, h)
    dist, live, held, known, length, alt, skip, race = journey(d, h)
    count = live.reshape(-1, 2, 5).sum(2)
    small = count.max(1) <= 3
    left = 115 - d.seconds.to_numpy()
    late = 3 * np.exp(-left.clip(0) / 30)
    p = np.exp(-dist / 1200) * live[:, None]
    t = p[:, :, :5].sum(2)
    b = p[:, :, 5:].sum(2)
    spread = t[:, 0] - t[:, 1]
    guard = b[:, 0] - b[:, 1]
    signed = late * (spread - guard)
    smooth = press["continuous"][:, 0]
    np.testing.assert_allclose(smooth, signed * np.tanh(2 * spread), atol=1e-10)
    drop = known & ~held
    assert (pre | ~drop).all() and not held[~pre].any()
    r = np.arange(len(d))
    focus = t.argmax(1)

    def timing(x, shift=0):
        margin = left[:, None] + shift - 3.2 - x / 220
        available = expit(margin / 2)
        avail = available.max(1)
        return np.where(known, 1 - avail, 0), np.where(known, avail - available[r, focus], 0)

    tight, detour = timing(length)
    diff = np.where(known, (length[:, 1] - length[:, 0]) / 1600, 0).clip(-2, 2)
    strength = late * (length.min(1) / 3000).clip(0, 2) * known

    def route(a, shift=0):
        loss, far = timing(a, shift)
        return np.c_[smooth, 3 * loss, 3 * far]

    # Use one contrast for deadline and a separate timing-independent
    # proximity term. A role control leaves all unheld snapshots fixed.
    models = dict(
        contrast=press["contrast"],
        continuous=smooth,
        clock=np.c_[smooth, 3 * tight],
        budget=route(length),
        wrong=route(alt),
        skip=route(skip),
        later=route(length, 10),
        sooner=route(length, -10),
        distance=np.c_[smooth, strength],
        mixed=np.c_[route(length), strength],
        gate=smooth * (1 - tight - detour),
        tilt=signed * np.tanh(2 * spread + diff),
        small=smooth * (1 - 0.5 * small),
        small_only=np.c_[smooth, smooth * small],
        dropped=np.c_[smooth, late * drop, late * race],
        contest=np.c_[route(length), late * drop, late * race],
        opening=np.c_[smooth, signed * np.tanh(diff)],
        ready=smooth * held,
        raw=late * (t - b).max(1),
    )
    details = dict(
        held=held,
        known=known,
        travel=length,
        skip=skip,
        race=race,
        tight=tight,
        detour=detour,
        focus=focus,
        left=left,
        small=small,
        count=count,
    )
    return pre, state, {k: v.reshape(len(d), -1) for k, v in models.items()}, details


def fit(state, models, y, parts):
    used = np.zeros(len(y), bool)
    v = {k: np.zeros(len(y)) for k in models}
    for a, b in parts:
        assert not used[b].any() and len(b)
        used[b] = True
        train, test = state[a], state[b]
        for k, z in models.items():
            tr, te = np.c_[train, z[a]], np.c_[test, z[b]]
            m = LogisticRegression(C=0.1, solver="newton-cholesky", tol=1e-6, max_iter=60).fit(tr, y[a])
            assert m.n_iter_.max() < 60
            v[k][b] = m.decision_function(te)
    return v, used


def update(dev, split, raw):
    cached, _ = estimates(dev, split)
    p = cached["base"]
    out = {}
    with np.load(OUT / f"presswin-{split}-local.npz") as f:
        for k, key in (("continuous", "continuous"), ("contrast", "contrast")):
            np.testing.assert_allclose(raw[k], f[key], atol=1e-8, rtol=0)
        baseline = f["base"]
    for k, x in raw.items():
        q = p.copy()
        use = (p > 0) & (p < 1) & (x != baseline)
        q[use] = expit(logit(p[use]) + 0.5 * (x - baseline)[use])
        out[k] = q
    np.testing.assert_allclose(out["continuous"], cached["continuous"], atol=1e-9)
    out["base"] = p
    return out


def report(dev, split, bank, controls):
    y = dev.win.to_numpy()
    w = weights(dev)
    sg = pd.factorize(dev.series)[0]
    mg = pd.factorize(dev["map"])[0]
    counts = np.random.default_rng(16).multinomial(16, np.full(16, 1 / 16), size=20000)
    rows = []
    for k, ctrl in controls:
        p, q = bank[ctrl], bank[k]
        diff = (p - y) ** 2 - (q - y) ** 2
        values = np.bincount(sg, w * diff)
        maps = np.bincount(mg, w * diff)
        lo, hi = np.quantile(counts @ values, [0.025, 0.975])
        omit = ~np.isin(sg, values.argsort()[-2:])
        stats = metrics(w @ losses(q, y))
        rows.append(
            dict(
                split=split,
                model=k,
                ref=ctrl,
                n=len(y),
                base=w @ ((p - y) ** 2),
                brier=stats[0],
                gain=w @ diff,
                low=lo,
                high=hi,
                series_up=(values > 0).sum(),
                maps_up=(maps > 0).sum(),
                omit2=np.average(diff[omit], weights=w[omit]),
                omit_map_min=((w @ diff - maps) / (1 - np.bincount(mg, w))).min(),
                ece=stats[2],
                bias=stats[3],
                logloss=stats[1],
            )
        )
    return rows


def core(d, dev, pre, state, models, controls, name):
    rows = []
    n = len(dev)
    for split in ("maps", "teams"):
        parts = ((tr[pre[tr]], te[pre[te]]) for _, _, tr, te in folds(d, split == "maps") if pre[te].any())
        v, used = fit(state, models, d.win.to_numpy(), parts)
        np.testing.assert_array_equal(used, pre & (np.arange(len(d)) < n))
        bank = update(dev, split, {k: x[:n] for k, x in v.items()})
        for q in bank.values():
            np.testing.assert_array_equal(q[~pre[:n]], bank["base"][~pre[:n]])
        np.savez(OUT / f"{name}-{split}-local.npz", **bank)
        rows.extend(report(dev, split, bank, controls))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(df.query("split=='maps'").round(6).to_string(index=False))


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    pre, state, models, z = build(d, h)
    np.savez(OUT / "leanclock-local.npz", pre=pre, **z)
    controls = [(k, "continuous") for k in models] + [(k, "base") for k in ("continuous", "contrast", "budget")]
    controls.extend(("budget", k) for k in ("wrong", "later", "sooner", "skip", "clock", "distance"))
    controls.extend((k, "budget") for k in ("mixed", "contest"))
    core(d, dev, pre, state, models, controls, "leanclock")


if __name__ == "__main__":
    main()

"""Predict a second death at the end of the actual first death tick.

Development replay only. This shifts the forecast clock. The shooter,
victim, elapsed ticks and pairwise first firearm hits through this tick
are now available. No position, equipment or aim update since the anchor.
Observe only each directed pair's first hit after that anchor. The most
recent of those first hits need not be the latest damage or discharge.
The five outcomes are as in gapreplychain16, including no strict reply.
"""

import numpy as np
import pandas as pd
from gapcascade16 import features
from gaplanehold16 import transfer
from gapreplychain16 import surroundings
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def first_hits(raw, tick, live, a, b, delay=0, rotate=False):
    """Mask before any pooling. Swap surviving fights across the killer's side only.

    Rotation moves the whole edge and reverse edge together. All hits to
    and from the victim, including the original duel, remain unchanged.
    """
    t = tick[:, None, None]
    hits = np.where((raw > 0) & (raw <= t - delay), raw, 0)
    slots = np.arange(10)[None, :]
    us = live & (slots // 5 == a[:, None] // 5)
    others = live & ~us & (slots != b[:, None])
    actor = a.copy()
    if rotate:
        for step in range(4, 0, -1):
            peer = a // 5 * 5 + (a + step) % 5
            actor = np.where(us[np.arange(len(a)), peer], peer, actor)
    result = []
    for group, target in [
        (slots == a[:, None], slots == b[:, None]),
        (us & (slots != a[:, None]), slots == b[:, None]),
        (slots == actor[:, None], others),
        (us & (slots != actor[:, None]), others),
    ]:
        region = group[:, :, None] & target[:, None, :]
        for directed in (hits, hits.transpose(0, 2, 1)):
            z = np.where(region, directed, 0)
            last = z.max((1, 2))
            result.extend([(z > 0).sum((1, 2)), (last > 0) * np.exp(-(tick - last) / 24)])
    return np.column_stack(result).astype("f")


def design(d, h, t, r):
    a, b, tick = t["killer"][r], t["victim"][r], t["first_tick"][r]
    assert np.all((tick >= 1) & (tick <= 192))
    live = h[r, -1, :, 5] > 0
    # Only need teammates sharing the same hypothetical victim to rebuild
    # surroundings, which also looks up a cyclic teammate for its placebo.
    g, actors = np.where(live & (np.arange(10)[None, :] // 5 == a[:, None] // 5))
    env, _ = surroundings(h, r[g], actors, b[g])
    values, p = features(d, h, r, a, b)
    full = np.c_[values[:, : p + 4], env[actors == a[g]]]
    clock = np.c_[full, tick, np.exp(-tick / 32)]
    raw = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    args = (raw, tick, live, a, b)
    history = first_hits(*args)
    wrong = first_hits(*args, rotate=True)
    np.testing.assert_array_equal(wrong[:, :8], history[:, :8])
    np.testing.assert_array_equal(wrong[:, 8:12:2] + wrong[:, 12::2], history[:, 8:12:2] + history[:, 12::2])
    # Changing every post-opening first-hit record must leave inputs unchanged.
    masked = np.where(raw > tick[:, None, None], 0, raw)
    np.testing.assert_array_equal(history, first_hits(masked, tick, live, a, b))
    forms = dict(
        full=full,
        clock=clock,
        history=np.c_[clock, history],
        wrong=np.c_[clock, wrong],
        strict=np.c_[clock, first_hits(*args, delay=1)],
        early=np.c_[clock, first_hits(*args, delay=32)],
    )
    more = values[:, 1] > 0
    allies = values[:, 0] > 1
    allowed = np.c_[np.ones(len(r), bool), more, more & allies, more, more & allies]
    return forms, allowed


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["killer"] >= 0)
    forms, allowed = design(d, h, t, r)
    reply = t["reply"][r]
    assert allowed[np.arange(len(r)), reply].all()
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        seen = np.zeros(len(r), bool)
        pred = {k: np.zeros((len(r), 5)) for k in forms}
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in partitions:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train = allowed[:, 1] & np.isin(r, tr)
            check = np.isin(r, te)
            assert not seen[check].any()
            seen[check] = True
            if not check.any():
                continue
            for key, x in forms.items():
                scale = StandardScaler().fit(x[train])
                fit = LogisticRegression(C=0.03, max_iter=500).fit(scale.transform(x[train]), reply[train])
                np.testing.assert_array_equal(fit.classes_, np.arange(5))
                assert fit.n_iter_.max() < 500
                q = fit.predict_proba(scale.transform(x[check])) * allowed[check]
                pred[key][check] = q / q.sum(1, keepdims=True)
        np.testing.assert_array_equal(seen, test)
        prob = {k: v[test] for k, v in pred.items()}
        ix = r[test]
        for v in prob.values():
            np.testing.assert_allclose(v.sum(1), 1)
        with np.load(OUT / f"gapreplychain-{split}-local.npz") as old:
            a, b = t["killer"][ix], t["victim"][ix]
            key = old["r"] * 100 + old["i"] * 10 + old["j"]
            target = ix * 100 + np.minimum(a, b) * 10 + np.maximum(a, b)
            at = np.searchsorted(key, target)
            np.testing.assert_array_equal(key[at], target)
            np.testing.assert_allclose(old["full"][at, a // 5], prob["full"], atol=1e-6)
        np.savez_compressed(OUT / f"gaplive-{split}-local.npz", r=ix, **prob)
        truth = np.eye(5)[reply[test]]
        g = pd.factorize(d.series.iloc[ix])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        den = w @ np.bincount(g, minlength=m)
        for index, label in enumerate(["none", "double", "ally", "trade", "other", "joint"]):
            cols = slice(None) if label == "joint" else slice(index, index + 1)
            losses = {k: ((v[:, cols] - truth[:, cols]) ** 2).sum(1) for k, v in prob.items()}
            for key, ref in [
                ("full", "full"),
                ("clock", "full"),
                ("history", "full"),
                ("history", "clock"),
                ("strict", "clock"),
                ("early", "clock"),
                ("wrong", "clock"),
                ("history", "wrong"),
                ("history", "strict"),
                ("history", "early"),
            ]:
                diff = losses[ref] - losses[key]
                sums = np.bincount(g, diff, minlength=m)
                low, high = np.quantile((w @ sums) / den, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        model=key,
                        ref=ref,
                        n=len(ix),
                        count=int(truth[:, cols].sum()),
                        forecast=prob[key][:, cols].sum(1).mean(),
                        brier=losses[key].mean(),
                        gain=diff.mean(),
                        low=low,
                        high=high,
                        improved=(sums > 0).sum(),
                        series=m,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplive.csv", index=False)
    print(out.query("target=='joint' and model=='history'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

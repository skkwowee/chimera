"""Conditional next death after a unique opener by +192 ticks, development only.

Score all live pairs in both directions (T first, CT first). Conditional
classes are no strict follow-up, same killer, ally kill, trade, and other
enemy kill within 128 ticks. Any cause qualifies. Earlier round end,
same-tick ambiguity or an invalid second kill counts as no follow-up.
The realized opener selects training and evaluation rows only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcascade16 import features, opening
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def labels(h):
    killer, victim, double = opening(h)
    live = h[:, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        delay, who = data["when"].astype(int), data["who"].astype(int)
    when = np.where(delay > 0, delay, 999)
    r = np.arange(len(h))
    first, second, third = when.argsort(1)[:, :3].T
    a, b, c = when[r, first], when[r, second], when[r, third]
    shooter = who[r, second]
    ok = (killer >= 0) & (b < c) & (b - a <= 128) & (shooter >= 0) & (shooter < 10)
    shooter = shooter.clip(0, 9)
    ok &= live[r, shooter] & live[r, second] & (when[r, shooter] > b) & (shooter // 5 != second // 5)
    reply = np.select([~ok, shooter == killer, shooter // 5 == killer // 5, second == killer], [0, 1, 2, 3], default=4)
    np.testing.assert_array_equal(reply == 1, double)
    return killer, victim, reply


def surroundings(h, row, a, b):
    """Potential fights between the remaining players, excluding both endpoints."""
    x = h[:, -1]
    live = x[:, :, 5] > 0
    aim = np.exp(-degrees(x) / 15)
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -1].copy()
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-dist / 800)
    peer = np.tile(np.arange(10), (len(h), 1))
    for i in range(10):
        for step in range(4, 0, -1):
            q = i // 5 * 5 + (i + step) % 5
            peer[live[:, q], i] = q
    # Cyclic living replacement of the initiating shooter, fixed primary victim.
    key = row * 100 + a * 10 + b
    order = key.argsort()
    target = row * 100 + peer[row, a] * 10 + b
    wrong = order[np.searchsorted(key[order], target)]
    np.testing.assert_array_equal(key[wrong], target)
    for start in range(0, len(row), 16000):
        z = slice(start, start + 16000)
        r, i, j = row[z], a[z], b[z]
        allies = (i // 5 * 5)[:, None] + np.arange(5)
        others = (j // 5 * 5)[:, None] + np.arange(5)
        us = live[r[:, None], allies] & (allies != i[:, None])
        them = live[r[:, None], others] & (others != j[:, None])
        valid = us[:, :, None] & them[:, None, :]
        rr, u, v = r[:, None, None], allies[:, :, None], others[:, None, :]
        close = near[rr, u, v]
        blocks = [
            (close * valid).max((1, 2)),
            (close * valid).sum((1, 2)),
            (us * near[r[:, None], allies, i[:, None]]).max(1),
        ]
        for actor, enemy in ((u, v), (v, u)):
            aim_at = aim[rr, actor, enemy]
            possible = seen[rr, actor, enemy]
            available = ready[rr, actor]
            for raw in [
                aim_at,
                possible,
                aim_at * close,
                aim_at * available * possible,
                close * available * (110 - x[rr, enemy, 5]),
            ]:
                blocks.append((raw * valid).max((1, 2)))
        if start == 0:
            result = np.empty((len(row), len(blocks)), np.float32)
        result[z] = np.column_stack(blocks)
    return result, wrong


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    row = np.repeat(r, 2)
    a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
    killer, victim, reply = labels(h)
    actual = (a == killer[row]) & (b == victim[row])
    np.testing.assert_array_equal(row[actual], np.flatnonzero(killer >= 0))
    values, p = features(d, h, row, a, b)
    env, wrong = surroundings(h, row, a, b)
    # Basic comparison already includes aim, sight, victim spacing and gear.
    # The extra block models same-angle clustering and surviving matchups.
    extra = np.c_[values[:, p : p + 4], env]
    inputs = dict(base=values[:, :p], full=np.c_[values[:, :p], extra], wrong=np.c_[values[:, :p], extra[wrong]])
    more = values[:, 1] > 0
    allies = values[:, 0] > 1
    allowed = np.c_[np.ones(len(row), bool), more, more & allies, more, more & allies]
    assert allowed[actual, reply[row[actual]]].all()
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        predictions = {k: np.zeros((len(row), 5)) for k in inputs}
        seen = np.zeros(len(d), bool)
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in partitions:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            assert not seen[te].any()
            seen[te] = True
            train = np.flatnonzero(actual & more & np.isin(row, tr))
            check = np.flatnonzero(np.isin(row, te))
            for key, x in inputs.items():
                scale = StandardScaler().fit(x[train])
                model = LogisticRegression(C=0.03, max_iter=500)
                model.fit(scale.transform(x[train]), reply[row[train]])
                assert model.n_iter_.max() < 500
                np.testing.assert_array_equal(model.classes_, np.arange(5))
                probs = model.predict_proba(scale.transform(x[check])) * allowed[check]
                predictions[key][check] = probs / probs.sum(1, keepdims=True)
        np.testing.assert_array_equal(seen[r], test)
        scores = {k: v.reshape(-1, 2, 5)[test] for k, v in predictions.items()}
        for q in scores.values():
            np.testing.assert_allclose(q.sum(2), 1)
        np.savez_compressed(OUT / f"gapreplychain-{split}-local.npz", r=r[test], i=i[test], j=j[test], **scores)
        at = np.flatnonzero(actual & seen[row])
        truth = np.eye(5)[reply[row[at]]]
        g = pd.factorize(d.series.iloc[row[at]])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        den = w @ np.bincount(g, minlength=m)
        for index, label in enumerate(["none", "double", "ally", "trade", "other", "joint"]):
            cols = slice(None) if label == "joint" else slice(index, index + 1)
            losses = {k: ((v[at, cols] - truth[:, cols]) ** 2).sum(1) for k, v in predictions.items()}
            for key, ref in [("base", "base"), ("full", "base"), ("wrong", "base"), ("full", "wrong")]:
                diff = losses[ref] - losses[key]
                sample = (w @ np.bincount(g, diff, minlength=m)) / den
                lo, hi = np.quantile(sample, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        model=key,
                        ref=ref,
                        n=len(at),
                        count=int(truth[:, cols].sum()),
                        forecast=predictions[key][at, cols].sum(1).mean(),
                        brier=losses[key].mean(),
                        gain=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
        print(split, len(at), truth.sum(0))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreplychain.csv", index=False)
    print(out.query("target=='joint' and model=='full'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()

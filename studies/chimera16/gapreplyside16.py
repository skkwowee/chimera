"""Which side gets the second kill? Offline spectator development only.
Remove each hypothetical victim from the cutoff rosters. Compare remaining
strength, coverage, health and activity without advancing to a future frame.
Train only on strict training followups. At prediction redistribute the
frozen reply mass across sides, preserving both within-side splits. Binary
evaluation assumes an observed strict sequence. Path and count scores use
all snapshots and marginalize over every hypothetical opening.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapreplychain16 import labels
from gapreplynet16 import FIRST, NET
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(h, row, a, b):
    x = h[:, -1]
    hp = x[:, :, 5]
    live = hp > 0
    aim = np.exp(-degrees(x) / 15)
    old = np.exp(-degrees(h[:, -2]) / 15)
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -1].copy()
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -1] > 0
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    injury = (h[:, -3, :, 5] - hp).clip(0)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-dist / 800)
    roster = np.stack([live, hp, x[:, :, 6], x[:, :, 7], injury, ready, shot], axis=2)
    # Actor-target features reuse current geometry for both directions.
    cover = aim * ready[:, :, None]
    potential = cover * (0.2 + 0.8 * seen) * near
    oriented = np.stack(
        [
            aim,
            near * aim,
            aim - old,
            seen,
            cover,
            cover * seen,
            potential,
            potential * (110 - hp[:, None]),
            potential * shot[:, :, None],
            near * ready[:, :, None] * (110 - hp[:, None]),
        ],
        axis=3,
    )
    parts = []
    for start in range(0, len(row), 8000):
        sl = slice(start, start + 8000)
        r, i, j = row[sl], a[sl], b[sl]
        u = i[:, None] // 5 * 5 + np.arange(5)
        v = j[:, None] // 5 * 5 + np.arange(5)
        k = r[:, None]
        left = live[k, u]
        right = live[k, v] & (v != j[:, None])
        valid = left[:, :, None] & right[:, None, :]
        stats = (roster[k, u] * left[..., None]).sum(1) - (roster[k, v] * right[..., None]).sum(1)
        rr = r[:, None, None]
        p = oriented[rr, u[:, :, None], v[:, None, :]] * valid[..., None]
        q = oriented[rr, v[:, None, :], u[:, :, None]] * valid[..., None]
        best = p.max((1, 2)) - q.max((1, 2))
        pressure = p[:, :, :, 6]
        threat = q[:, :, :, 6]
        focus = pressure.sum(1).max(1) - threat.sum(2).max(1)
        breadth = pressure.max(2).sum(1) - threat.max(1).sum(1)
        # The opener is the one distinct remaining role. Separate its
        # immediate coverage from the rest of the opening side.
        attack = (p[:, :, :, 1] * (u == i[:, None])[:, :, None]).max((1, 2))
        risk = (q[:, :, :, 1] * (u == i[:, None])[:, :, None]).max((1, 2))
        parts.append(
            np.c_[
                stats,
                best,
                focus,
                breadth,
                attack - risk,
                i < 5,
                x[r, 0, 13],
                hp[r, i],
                ready[r, i],
                shot[r, i],
                injury[r, i],
                aim[r, i, j] - aim[r, j, i],
            ].astype("f")
        )
    return np.concatenate(parts)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    row = np.repeat(r, 2)
    a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
    x = design(h, row, a, b)
    killer, victim, reply = labels(h)
    realized = (killer[row] == a) & (victim[row] == b) & (reply[row] > 0)
    np.testing.assert_array_equal(row[realized], np.flatnonzero(reply > 0))
    target = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    actual = (reply > 0) & (reply <= 2)
    out = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        rr = row[test.repeat(2)]
        true = realized[test.repeat(2)]
        idx, start = np.unique(r[test], return_index=True)
        with (
            np.load(OUT / f"gapopener-{split}-local.npz") as first,
            np.load(OUT / f"gapreplychain-{split}-local.npz") as second,
        ):
            for key, v in dict(r=r, i=i, j=j).items():
                for cache in (first, second):
                    np.testing.assert_array_equal(cache[key], v[test])
            opening = first["first"]
            full = second["full"].reshape(-1, 5)
        mass = full[:, 1:].sum(1)
        wins = full[:, 1:3].sum(1)
        old = wins / mass.clip(min=1e-30)
        new = np.zeros(len(rr))
        glob = np.flatnonzero(test.repeat(2))
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train = np.flatnonzero(realized & np.isin(row, tr))
            check = np.flatnonzero(np.isin(rr, te) & (mass > 0))
            if not len(check):
                continue
            sc = StandardScaler()
            model = LogisticRegression(C=0.01, max_iter=400).fit(sc.fit_transform(x[train]), actual[row[train]])
            assert model.n_iter_.max() < 400
            new[check] = model.predict_proba(sc.transform(x[glob[check]]))[:, 1]
        assert np.array_equal(new > 0, mass > 0)
        revised = full.copy()
        for s, rate in [(slice(1, 3), new), (slice(3, 5), 1 - new)]:
            total = full[:, s].sum(1)
            assert np.array_equal(total > 0, mass > 0)
            revised[:, s] *= (mass * rate / total.clip(min=1e-30))[:, None]
        np.testing.assert_allclose(revised.sum(1), 1)
        assert not revised[full == 0].any()
        seq = {}
        for name, prob in dict(full=full, new=revised).items():
            joint = np.add.reduceat(opening[:, :, None] * prob.reshape(-1, 2, 5), start, axis=0)
            seq[name] = np.c_[1 - joint.sum((1, 2)), joint.reshape(len(idx), 10)]
        with np.load(OUT / f"gapreplymix-{split}-local.npz") as check:
            np.testing.assert_array_equal(idx, check["r"])
            np.testing.assert_allclose(seq["full"], check["full"], atol=1e-12)
        for statistic in [FIRST, abs(NET - FIRST)]:
            np.testing.assert_allclose(seq["new"] @ statistic, seq["full"] @ statistic, atol=1e-12)
        np.savez_compressed(OUT / f"gapreplyside-{split}-local.npz", r=idx, **seq)
        y = np.eye(11)[target[idx]]
        losses = {}
        for name, rate in dict(full=old, new=new).items():
            prob = seq[name]
            err = prob - y
            losses[name] = dict(
                side=(actual[rr[true]] - rate[true]) ** 2,
                paths=(err**2).sum(1),
                logloss=-np.log(prob[np.arange(len(idx)), target[idx]]),
                net_count=(err @ NET) ** 2,
                second_count=(err @ (NET - FIRST)) ** 2,
                response_cross=2 * (err @ FIRST) * (err @ (NET - FIRST)),
            )
        for key, ref in losses["full"].items():
            at = rr[true] if key == "side" else idx
            loss = losses["new"][key]
            out.append(
                dict(
                    split=split,
                    task=key,
                    n=len(at),
                    reference=ref.mean(),
                    score=loss.mean(),
                    **setup(d, at)(ref - loss),
                )
            )
    out = pd.DataFrame(out)
    out.to_csv(OUT / "gapreplyside.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()

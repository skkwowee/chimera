"""As-of-death T-win diagnostic on all development window openers.
The sampled death need not be the round's first. Compare frozen earlier
roster features with survivor totals at the death tick. The lagged controls
use the same observed survivor mask and refreshed phase. Lagged facing
keeps positions fixed. Cycle moves orientations within living teammates.
Positive ammo with no reload is a readiness proxy, not an equip timer.
Flash duration is treated as a reported run, not a countdown. Angles do
not certify visual contact. Series intervals hold predictions fixed.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapdouble16 import setup
from gaplanehold16 import transfer
from gaplivewin16 import design as earlier
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, h):
    r, old, active = earlier(d, h)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        x, lags, fire, steps = [z[k] for k in ("x", "lags", "fire", "steps")]
    assert lags[-1] == 0 and lags[-2] == 1 and (np.diff(lags) < 0).all()
    t = timeline(h)
    ix = np.arange(len(r))
    victim = t["victim"][r]
    mask = h[r, -1, :, 5] > 0
    mask[ix, victim] = False
    valid = mask[:, None, :] & (x[:, :, :, 5] > 0)
    # Missing player frames carry the most recent observed state only.
    idx = np.maximum.accumulate(np.where(valid, np.arange(len(lags))[None, :, None], -1), axis=1)

    def sample(lag):
        j = np.flatnonzero(lags == lag).item()
        index = idx[:, j]
        assert (index[mask] >= 0).all()
        return x[ix[:, None], index.clip(min=0), np.arange(10)]

    now = sample(0)
    previous = sample(32)
    phase = x[:, -1, :, 13].max(1)
    count = mask.reshape(-1, 2, 5).sum(2)
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64

    def diff(z):
        z = z * mask
        return z[:, :5].sum(1) - z[:, 5:].sum(1)

    def health(frame):
        return np.c_[diff(frame[:, :, 5]), diff(frame[:, :, 6]), diff(frame[:, :, 7])]

    post = old["post"]
    base = np.c_[post, phase, phase * clock, count * phase[:, None]]
    fresh = np.c_[base, health(now)]
    # Repeated equal positive reports are assumed to be the same flash.
    last = np.zeros(mask.shape)
    onset = np.zeros(mask.shape)
    for j, lag in enumerate(lags):
        value = x[:, j, :, 14]
        start = valid[:, j] & (value != last)
        onset = np.where(start, lag, onset)
        last = np.where(valid[:, j], value, last)
    flash = np.maximum(last - onset / 64, 0)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    weapon = np.c_[diff(ready), diff(now[:, :, 9]), diff(now[:, :, 10]), diff(now[:, :, 8].clip(0, 30)), diff(flash)]
    movement = np.c_[
        diff(np.linalg.norm(now[:, :, :2] - previous[:, :, :2], axis=2).clip(max=125)),
        diff(fire[:, -4:].sum(1) > 0),
        diff(steps[:, -4:, :, 0].sum(1) > 0),
    ]
    same = np.arange(10) // 5
    cross = mask[:, :, None] & mask[:, None, :] & (same[:, None] != same[None])
    pos = now[:, :, :3]
    near = np.exp(-np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3) / 800)

    def coverage(angles):
        pose = now.copy()
        pose[:, :, 3:5] = angles
        aim = np.exp(-degrees(pose) / 15) * cross
        gun = aim * (ready & (flash < 0.1))[:, :, None]
        return np.c_[diff(aim.max(2)), diff((aim * near).max(2)), diff(gun.max(2)), diff((gun * near).max(2))]

    peer = np.tile(np.arange(10), (len(r), 1))
    for k in range(10):
        for step in range(4, 0, -1):
            q = k // 5 * 5 + (k + step) % 5
            peer[mask[:, q], k] = q
    aim = coverage(now[:, :, 3:5])
    lag = coverage(previous[:, :, 3:5])
    wrong = coverage(now[ix[:, None], peer, 3:5])
    pooled = np.c_[fresh, weapon, movement]
    forms = dict(
        post=post,
        phase=base,
        hp=np.c_[base, diff(now[:, :, 5])],
        fresh=fresh,
        duplicate=np.c_[base, health(h[r, -1])],
        delta=np.c_[base, health(now) - health(h[r, -1])],
        hp_drop=np.c_[base, diff(now[:, :, 5] - h[r, -1, :, 5])],
        prehit=np.c_[base, health(sample(1))],
        stale=np.c_[base, health(previous)],
        weapon=np.c_[fresh, weapon],
        motion=np.c_[fresh, movement],
        aim=np.c_[fresh, aim],
        pooled=pooled,
        full=np.c_[pooled, aim],
        lag=np.c_[pooled, lag],
        wrong=np.c_[pooled, wrong],
    )
    assert all(np.isfinite(z).all() for z in forms.values())
    return r, forms, active, (~valid[:, -1] & mask).any(1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, forms, active, missing = design(d, h)
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler()
                model = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(x[train]), y[train])
                assert model.n_iter_.max() < 300 and np.isnan(pred[key][check]).all()
                pred[key][check] = model.predict_proba(sc.transform(x[check]))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        with np.load(OUT / f"gaplivewin-{split}-local.npz") as prev:
            np.testing.assert_array_equal(prev["r"], r[test])
            np.testing.assert_allclose(prev["post"], pred["post"][test])
            pred["original"] = np.full(len(r), np.nan)
            pred["original"][test] = prev["new"]
        for scope, ok in dict(all=test, active=test & active).items():
            diff = setup(d, r[ok])
            truth = y[ok]
            compare = [
                ("post", "post"),
                ("phase", "post"),
                ("hp", "phase"),
                ("fresh", "hp"),
                ("fresh", "phase"),
                ("fresh", "post"),
                ("fresh", "duplicate"),
                ("delta", "phase"),
                ("hp_drop", "phase"),
                ("delta", "hp_drop"),
                ("delta", "fresh"),
                ("fresh", "prehit"),
                ("fresh", "stale"),
                ("weapon", "fresh"),
                ("motion", "fresh"),
                ("aim", "fresh"),
                ("full", "fresh"),
                ("full", "pooled"),
                ("full", "wrong"),
                ("full", "lag"),
                ("full", "original"),
            ]
            for model, ref in compare:
                p = pred[model][ok]
                loss = (p - truth) ** 2
                slope = LogisticRegression(C=1e6).fit(logit(p)[:, None], truth).coef_[0, 0]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=ok.sum(),
                        missing=missing[ok].sum(),
                        win=truth.mean(),
                        forecast=p.mean(),
                        slope=slope,
                        brier=loss.mean(),
                        **diff((pred[ref][ok] - truth) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapfreshwin.csv", index=False)
    print(out.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

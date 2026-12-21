"""One chronological replay alert per round at most, fixed rules.
At least two living players per side, no sampled potential sight and no
firearm discharge in the preceding 32 ticks. First firearm damage must
land in ticks 64..192. Earlier damage fails, even if another pair hits later.
Raw and normalized weights rank pairs identically, but gate at different
times. Direct estimates the delayed event on training windows only. All
methods name the same top three given the same snapshot. The score sums
are ranking heuristics, not calibrated probabilities. First-pair ties split
credit. Budget comparison also reports expected successes if each method's
alerts were thinned uniformly to a common count, with no outcome selection.
Only the unthinned policies are online. Intervals resample whole series.
"""

import numpy as np
import pandas as pd
from gapallocevent16 import scores
from gapcall16 import choose
from gaplanehold16 import transfer
from gaprace16 import design
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, models, clock = design(h)
    live = h[r, -1, :, 5] > 0
    eligible = live[:, :5, None] & live[:, None, 5:]
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    hidden = ~((view[:, :5, 5:] | view[:, 5:, :5].transpose(0, 2, 1)) & eligible).any((1, 2))
    x = models["forward"][::2, 1:][hidden]
    tick = clock[hidden].min(1)
    r = r[hidden]
    pair = eligible[hidden]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = tick <= 192
    late = hit & (tick >= 64)
    directed = (gun == tick[:, None, None]) & hit[:, None, None]
    first = directed[:, :5, 5:] | directed[:, 5:, :5].transpose(0, 2, 1)
    assert not (first & ~pair).any()
    count = first.sum((1, 2))
    np.testing.assert_array_equal(count > 0, hit)
    target = first.reshape(-1, 25) / count.clip(min=1)[:, None]
    shot = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    shot = np.where(shot > 0, shot, 193).min(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    output = []
    for split in ("teams", "maps", "extra"):
        extra = split == "extra"
        check = (r >= n) == extra
        path = "gapallocx-extra" if extra else f"gaplanes-{split}"
        with np.load(OUT / (path + "-local.npz")) as cache:
            raw = np.zeros((len(d), 25))
            raw[cache["r"], cache["i"] * 5 + cache["j"] - 5] = cache["forward"]
            raw = raw[r]
        np.testing.assert_array_equal(raw[check] > 0, pair[check].reshape(-1, 25))
        named = scores(raw[check], target[check])
        credit = np.zeros(len(r))
        credit[check] = named["top3"]
        good = late * credit
        total = raw.sum(1)
        top = np.sort(raw, axis=1)[:, -3:].sum(1)
        share = top / total.clip(min=1e-12)
        direct = np.full(len(r), np.nan)
        for _, name, tr, te in transfer(d, n) if extra else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert np.isnan(direct[b]).all()
            sc = StandardScaler()
            fit = LogisticRegression(C=0.05, max_iter=300).fit(sc.fit_transform(x[a]), late[a])
            direct[b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
        np.testing.assert_array_equal(np.isfinite(direct), check)
        series = pd.factorize(d.series.iloc[r].where(check))[0]
        m = series.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        for level, raw_cut, share_cut, dir_cut, combo_cut in [
            ("lower", 0.4, 0.70, 0.20, 0.14),
            ("higher", 0.65, 0.85, 0.30, 0.22),
        ]:
            rules = dict(
                raw=top >= raw_cut,
                share=share >= share_cut,
                direct=direct >= dir_cut,
                combined=direct * share >= combo_cut,
                blend=direct * np.minimum(top, 0.8) >= raw_cut * dir_cut,
                moderate=(top >= raw_cut) & (top <= 1.0),
                first=check,
            )
            picks = {k: choose(rd, sec, check & v) for k, v in rules.items()}
            budget = min(map(len, picks.values()))
            ref = picks["raw"]
            reference = boot @ np.bincount(series[ref], good[ref], minlength=m)
            denom = boot @ np.bincount(series[ref], minlength=m)
            for model, p in picks.items():
                g = series[p]
                mass = boot @ np.bincount(g, minlength=m)
                hits = boot @ np.bincount(g, good[p], minlength=m)
                ok = (mass > 0) & (denom > 0)
                low, high = np.quantile(hits[ok] / mass[ok] - reference[ok] / denom[ok], [0.025, 0.975])
                base = np.unique(rd[check])
                assert len(p) == len(np.unique(rd[p]))
                output.append(
                    dict(
                        split=split,
                        level=level,
                        model=model,
                        eligible=len(base),
                        calls=len(p),
                        series=len(np.unique(g)),
                        no_damage=(~hit[p]).sum(),
                        early=(tick[p] < 64).sum(),
                        late=late[p].sum(),
                        ties=(late[p] & (count[p] > 1)).sum(),
                        wrong_pair=late[p].sum() - good[p].sum(),
                        success=good[p].sum(),
                        false=len(p) - good[p].sum(),
                        precision=good[p].mean(),
                        strict_unique=(good[p] * (count[p] == 1)).sum(),
                        no_early_shot=(good[p] * (shot[p] >= 64)).sum(),
                        median_lead=np.median(tick[p][good[p] > 0]) / 64,
                        budget=budget,
                        matched_success=budget * good[p].mean(),
                        vs_raw=good[p].mean() - good[ref].mean(),
                        low=low,
                        high=high,
                    )
                )
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gapalloclead.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

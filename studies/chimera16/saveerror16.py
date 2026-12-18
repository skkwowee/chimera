"""Postplant defensive win residuals, scored development only.

No actual save/retake label is assumed. Use cutoff kit, clock, motion
and directed route proxies only. Positive residual = CT underestimated.
Weights follow the incumbent's series-round-window weighting, normalized
within each slice. Bootstrap resamples series, retaining fixed forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")
BASE = OUT.parent / "chimera12"
PAST = OUT.parent / "chimera15"


def groups(d, ix):
    past = np.load(OUT / "retakeprogress-local.npz")
    np.testing.assert_array_equal(past["ix"][: len(ix)], ix)
    h = np.load(BASE / "history.npy", mmap_mode="r")[ix, -1]
    loc = past["length"][: len(ix)]
    trusted = past["trusted"][: len(ix)]
    ct = h[:, 5:, 5] > 0
    n = ct.sum(1)
    rivals = (h[:, :5, 5] > 0).sum(1)
    elapsed = np.load(PAST / "clock_local.npy")[ix, 0]
    kit = (np.load(OUT / "kits-local.npy")[ix, -1, 5:] > 0) & ct
    active = ((np.load(PAST / "observed_local.npy", mmap_mode="r")[ix, -1, 5:, 3] > 0) & ct).any(1)
    left = 40 - elapsed
    available = ~active & (n > 0)
    distance = loc[:, -1]
    budget = left[:, None] - 10 + 5 * kit - distance / 250
    slack = np.where(ct, budget, -np.inf).max(1)
    near = np.where(ct, distance, np.inf).min(1)
    known = available & (elapsed >= 2) & (trusted[:, 0] & trusted[:, -1] | ~ct).all(1)
    delta = loc[:, 0] - distance
    go = ((delta > 100) & ct).any(1)
    back = ((delta < -100) & ct).any(1)
    money = np.where(ct, h[:, 5:, 7], 0).sum(1) / n.clip(min=1)
    danger = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:, :5, 5:].any((1, 2, 3))
    allrows = np.ones(len(n), bool)
    flags = dict(
        all=allrows,
        active=active,
        available=available,
        known=known,
        unknown=available & ~known,
        kit=kit.any(1),
        no_kit=~kit.any(1),
        alone=n == 1,
        behind=n < rivals,
        even=n == rivals,
        ahead=n > rivals,
        far=near > 1000,
        near=near < 300,
        low_gear=money < 3000,
        high_gear=money >= 3000,
        exposed=danger,
        hidden=~danger,
    )
    result = {("base", k): (v if k in ("all", "active") else v & available) for k, v in flags.items()}
    for name, x, bounds in [("clock", left, [5, 10, 15, 20, 30]), ("slack", slack, [0, 5, 10, 20])]:
        for lo, hi in zip([-np.inf] + bounds, bounds + [np.inf]):
            result[name, f"{lo}_to_{hi}"] = available & (x > lo) & (x <= hi)
    for key, mask in dict(
        approach=go & ~back,
        retreat=back & ~go,
        mixed=go & back,
        flat=~go & ~back,
        all_back=((delta < -100) | ~ct).all(1),
        no_approach=~go,
        any_approach=go,
    ).items():
        for subset, sub in dict(
            all=allrows,
            early=left > 20,
            late=left <= 20,
            kit=kit.any(1),
            no_kit=~kit.any(1),
            behind=n < rivals,
            contest=n >= rivals,
            feasible=slack > 5,
            hidden=~danger,
            far=near > 1000,
            pricey=money >= 3000,
        ).items():
            result[key, subset] = known & mask & sub
    return result


def check_slack():
    """Independent extra-development label check, not an inference rule.
    Free kit assumes instant kit access by any defender, for sensitivity.
    Subsequent inventory is for diagnostics only, never forecast input.
    """
    d = pd.concat([pd.read_csv(BASE / k / "rows.csv") for k in ("", "extra")], ignore_index=True)
    n = len(pd.read_csv(BASE / "rows.csv"))
    route = np.load(OUT / "retakeprogress-local.npz")
    ix = route["ix"]
    hp = np.concatenate([np.load(BASE / k / "history.npy", mmap_mode="r")[:, -1, 5:, 5] for k in ("", "extra")])
    live = hp[ix] > 0
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:] * live
    active = (np.load(PAST / "observed_local.npy", mmap_mode="r")[ix, -1, 5:, 3] * live).any(1)
    elapsed = np.load(PAST / "clock_local.npy")[ix, 0]
    path = route["length"][:, -1]
    frame = d.iloc[ix].copy()
    keys = ["series", "demo", "round"]
    frame["kit"] = kit.any(1)
    frame = frame.sort_values(keys + ["seconds"], ascending=False)
    later = frame.groupby(keys).kit.cummax().loc[ix].to_numpy()
    result = []
    for name, access in [("current_kit", kit), ("instant_kit", 1)]:
        slack = np.where(live, 40 - elapsed[:, None] - 10 + 5 * access - path / 250, -np.inf).max(1)
        for label, split in [("scored", ix < n), ("extra", ix >= n)]:
            mask = split & (slack <= 0) & ~active & live.any(1)
            sample = d.iloc[ix[mask]]
            result.append(
                dict(
                    split=label,
                    group="label_check",
                    subset=name,
                    windows=len(sample),
                    rounds=len(sample.drop_duplicates(keys)),
                    series=sample.series.nunique(),
                    ct_wins=(1 - sample.win).sum(),
                    later_kit=(mask & later & ~kit.any(1)).sum(),
                )
            )
    return result


def main():
    d = pd.read_csv(BASE / "rows.csv")
    ix = np.flatnonzero(np.load(BASE / "history.npy", mmap_mode="r")[:, -1, 0, 13] > 0)
    masks = groups(d, ix)
    keys = ["series", "demo", "round"]
    count = d.groupby(keys).series.transform("size")
    rounds = d.drop_duplicates(keys).groupby("series").size()
    w = (1 / (count * d.series.map(rounds) * len(rounds))).to_numpy()[ix]
    sid = pd.factorize(d.series)[0][ix]
    rid = d.groupby(keys).ngroup().to_numpy()[ix]
    y = 1 - d.win.to_numpy()[ix]
    ids = np.random.default_rng(16).integers(len(rounds), size=(4000, len(rounds)))
    rows = []
    for split in ["teams", "maps"]:
        p = 1 - np.load(OUT / f"forkmix-{split}-local.npz")["both"][ix]
        for (group, sub), m in masks.items():
            if not m.any():
                continue
            weight = w[m] / w[m].sum()
            error = y[m] - p[m]
            num = np.bincount(sid[m], weights=weight * error, minlength=len(rounds))
            den = np.bincount(sid[m], weights=weight, minlength=len(rounds))
            a, b = num[ids].sum(1), den[ids].sum(1)
            lower, upper = np.quantile(a[b > 0] / b[b > 0], [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    group=group,
                    subset=sub,
                    windows=m.sum(),
                    rounds=len(set(rid[m])),
                    series=(den > 0).sum(),
                    under=(num > 0).sum(),
                    actual=weight @ y[m],
                    pred=weight @ p[m],
                    gap=weight @ error,
                    lower=lower,
                    upper=upper,
                    brier=weight @ (error**2),
                    share=w[m].sum(),
                    constant_gain=w[m].sum() * (weight @ error) ** 2,
                )
            )
    rows.extend(check_slack())
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "saveerror.csv", index=False)
    print(
        out[(out.split == "teams") & ((out.subset == "all") | out.group.isin(["clock", "slack"]))]
        .round(5)
        .to_string(index=False)
    )
    print(out[out.windows >= 60].nlargest(12, "constant_gain").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

"""What happened after the defenders moved away together?

First eligible retreat per round. Match without replacement at the same
landmark, same live counts on both sides, no earlier retreat, no lost HP
since plant. Use starting distance, equipment and forecast to break ties.
A control can qualify later. This is descriptive, without a causal claim.
Equipment is sampled on the next round_start event, before freeze end.
"""

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def outcomes(d):
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, age, x, live, line = [z[k] for k in ("r", "tick", "age", "x", "live", "line")]
    with np.load(OUT / "fusefield-local.npz") as z:
        j = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(r, z["r"][j])
        hp = z["x"][j, -1, :, 5]
        price = z["x"][j, -1, 5:, 7]
        dist = z["line"][j, -1, 5:]
    start = np.where(live[:, 5:], dist, np.inf).min(1)
    clean = (hp == x[:, -1, :, 5]).all(1)
    delta = line[:, -1, 5:] - dist
    all_away = np.where(live[:, 5:], delta, np.inf).min(1) > 200
    flag = choose(r, age, clean & all_away)
    with np.load(OUT / "fuseform-flags-local.npz") as z:
        np.testing.assert_array_equal((r[flag], tick[flag]), (z["r"][z["marked"]], z["tick"][z["marked"]]))
    carry = np.load(OUT / "fusecarry-local.npy")
    future = {int(key): v for key, v in zip(carry[::5, 0], carry.reshape(-1, 5, 7), strict=True)}
    records = []
    for key, plant, bomb, a, e in rounds(d):
        for k in np.flatnonzero((r == key) & clean):
            t = tick[k] - plant
            ct = live[k, 5:]
            end = a[-1, 5:, 0] > 0
            assert not end[~ct].any()
            subset = a[t + 1 :, 5:, :]
            active = subset[:, :, 0] > 0
            distance = np.linalg.norm(subset[:, :, 2:5] - bomb, axis=2)
            close = ((distance < 350) & active).any()
            back = ((distance <= dist[k]) & active).any()
            fired = e[t + 1 :, 5:, 4].any()
            tried = (active & (subset[:, :, 1] > 0)).any()
            q = future.get(key)
            row = dict(
                k=k,
                r=key,
                tick=tick[k],
                time=age[k],
                start=start[k],
                plant_gear=price[k, ct].mean(),
                ct=ct.sum(),
                ts=live[k, :5].sum(),
                win=1 - d.win.iloc[key],
                fired=fired,
                tried=tried,
                close=close,
                back=back,
                alive=end.sum(),
                all_alive=end.sum() == ct.sum(),
                any_alive=end.any(),
                follow=q is not None,
            )
            if q is not None:
                np.testing.assert_array_equal(q[:, 1], np.arange(5, 10))
                np.testing.assert_array_equal(q[:, 3], end)
                nxt = q[ct, 5]
                row.update(
                    retained=(nxt > 2000).sum(),
                    some=(nxt > 2000).any(),
                    opening=nxt.mean(),
                    buy=q[ct, 6].mean(),
                    late=q[ct, 4].sum(),
                )
            records.append(row)
    data = pd.DataFrame(records).sort_values("k").reset_index(drop=True)
    data["first"] = data.k.isin(flag)
    data["risk"] = data.groupby("r")["first"].cumsum().eq(0)
    assert data["first"].sum() == len(flag)
    return data


def controls(x):
    # One control clock per round in this descriptive comparison.
    used = set()
    cases = []
    ref = []
    for a, z in x[x["first"]].iterrows():
        choices = x[x.risk & x.time.eq(z.time) & x.ct.eq(z.ct) & x.ts.eq(z.ts) & ~x.r.isin(used)]
        if choices.empty:
            continue
        cost = (
            abs(choices.p - z.p) / 0.1
            + abs(choices.start - z.start) / 800
            + abs(choices.plant_gear - z.plant_gear) / 3000
        )
        b = cost.idxmin()
        cases.append(a)
        ref.append(b)
        used.add(x.at[b, "r"])
    return cases, ref


def interval(d, a, b):
    """Resample whole series jointly across arms, with the matches fixed."""
    g = pd.factorize(d.series.iloc[np.r_[a.r.to_numpy(), b.r.to_numpy()]])[0]
    m = int(g.max()) + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)

    def rate(z, ids):
        den = boot @ np.bincount(ids, weights=z.ct, minlength=m)
        num = boot @ np.bincount(ids, weights=z.retained, minlength=m)
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)

    diff = rate(a, g[: len(a)]) - rate(b, g[len(a) :])
    return dict(
        delta=a.retained.sum() / a.ct.sum() - b.retained.sum() / b.ct.sum(),
        low=np.nanquantile(diff, 0.025),
        high=np.nanquantile(diff, 0.975),
    )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    full = outcomes(d)
    rows = []
    for split, use in (("maps", full.r < n), ("extra", full.r >= n)):
        x = full[use].copy()
        with np.load(OUT / f"fusevalue-{split}-local.npz") as z:
            j = np.searchsorted(z["r"], x.r)
            np.testing.assert_array_equal(x.r, z["r"][j])
            x["p"] = 0.5 * (z["win_direct_full_5"][j] + z["win_lean_full_5"][j])
        cases, ref = controls(x)
        a, b = x.loc[cases], x.loc[ref]
        eq = a.follow.to_numpy() & b.follow.to_numpy()
        marked = x[x["first"]]
        for group, t in dict(
            all=marked, multi=marked[marked.ct >= 2], paired=a, reference=b, both_follow=a[eq], ref_follow=b[eq]
        ).items():
            follow = t[t.follow]
            row = dict(
                split=split,
                scope=group,
                n=len(t),
                expected=t.p.sum(),
                start=t.start.mean(),
                age=t.time.mean(),
                plant_gear=t.plant_gear.mean(),
                **{
                    k: t[k].sum()
                    for k in ("ct", "win", "fired", "tried", "close", "back", "alive", "all_alive", "any_alive")
                },
                next_round=len(follow),
                next_ct=follow.ct.sum(),
                retained=follow.retained.sum(),
                some=follow.some.astype(int).sum(),
                late=follow.late.sum(),
                opening_mean=follow.opening.mean(),
                buy_mean=follow.buy.mean(),
            )
            if group == "both_follow":
                row.update(interval(d, a[eq], b[eq]))
            rows.append(row)
        for _, q in marked[marked.follow].sort_values("opening", ascending=False).head(2).iterrows():
            rec = d.iloc[int(q.r)]
            print(split, rec.demo, rec["round"], q.tick, q.time, q.ct, q.fired, q.tried, q.alive, q.retained, q.opening)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseexit.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

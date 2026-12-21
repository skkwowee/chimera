"""Choose one spectator POV at the original raw 50% clock, once per round.

Rank by incident share over all live enemies or restrict to the highest
probability pair. Directional controls use frozen conditional T-first scores.
For involvement calibration only, approximate the union of pair events by
one minus the product of their complements. Pair events are dependent.
This heuristic is neither the normalized share nor a fitted probability.

First actor and receiver include ties on the earliest firearm damage tick
anywhere in the next 3 s. A wrong player misses an exchange that occurs
elsewhere. Lead is to this player's first exchange in either direction.
Multi-hidden requires two or more living players per side and no sampled
current opponent sight on either team. first_hidden triggers the first
eligible call independently. Other scopes subset the original clocks.
Late uses the future first damage at 1-3 s for diagnostics only.
All data are offline development predictions, with no player knowledge claim.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from gapcall16 import choose
from gapconvalue16 import index
from gaplanehold16 import transfer
from gappairside16 import directional
from gapreadyfirst16 import readiness
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def extra_scores(d, h, n):
    """Fit gapreadyfirst16 controls on untied scored hits, excluding both test teams."""
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    t = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    t = np.where((t > 0) & (t <= 192), t, 193)
    use = (r >= n) | (t[:, 0] != t[:, 1])
    r, i, j, t = [v[use] for v in (r, i, j, t)]
    target = t[:, 0] < t[:, 1]
    assert (r < n).sum() == 4104
    test = r >= n
    with np.load(OUT / "gapallocx-extra-local.npz") as z:
        np.testing.assert_array_equal(25 * r[test] + 5 * i[test] + j[test] - 5, index(z))
        p, back = z["forward"], z["reverse"]
    base = directional(h, r, i, j)["forward"]
    ready = readiness(h, r, i, j)
    pred = {key: np.full(len(r), np.nan) for key in ("history", "peer")}
    for _, _, tr, te in transfer(d, n):
        train, check = np.isin(r, tr), np.isin(r, te)
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not train[test].any() and not check[~test].any()
        for key, scores in pred.items():
            sc = StandardScaler()
            data = sc.fit_transform(np.c_[base[train], ready[key][train]])
            fit = LogisticRegression(C=0.03, max_iter=400).fit(data, target[train])
            assert fit.n_iter_.max() < 400 and np.isnan(scores[check]).all()
            scores[check] = fit.predict_proba(sc.transform(np.c_[base[check], ready[key][check]]))[:, 1]
    assert all(np.array_equal(np.isfinite(v), test) for v in pred.values())
    r, i, j = r[test], i[test], j[test]
    scores = {k: v[test] for k, v in pred.items()}
    np.savez_compressed(OUT / "gapallocready-extra-local.npz", r=r, i=i, j=j, **scores)
    options = {k: v / np.bincount(r, weights=v)[r] for k, v in [("matched", p), ("backward", back)]}
    return r, i, j - 5, p, options, scores["history"], scores["peer"]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    live = h[:, -1, :, 5] > 0
    possible = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    multi = live.reshape(-1, 2, 5).sum(2).min(1) >= 2
    hidden = ~(possible[:, :5, 5:].any((1, 2)) | possible[:, 5:, :5].any((1, 2)))
    rows = []
    for split in ("teams", "maps", "extra"):
        if split == "extra":
            r, i, j, p, options, direction, swapped = extra_scores(d, h, n)
        else:
            r, i, j, p, options = pairing(split)
            with np.load(OUT / f"gapreadyfirst-{split}-local.npz") as z:
                np.testing.assert_array_equal(25 * r + 5 * i + j, index(z))
                direction, swapped = z["history"], z["peer"]
        order = np.argsort(-p, kind="stable")
        tops = np.full(len(d), -1)
        win, pos = np.unique(r[order], return_index=True)
        tops[win] = order[pos]
        series = np.full(len(d), -1)
        series[win] = pd.factorize(d.series.iloc[win])[0]
        groups = series.max() + 1
        assert groups == (45 if split == "extra" else 16)
        boot = np.random.default_rng(16).multinomial(groups, np.ones(groups) / groups, size=5000)
        eligible = (tops >= 0) & (p[tops] >= 0.5)
        alerts = choose(rd, d.seconds.to_numpy(), eligible)
        if split != "extra":
            assert len(alerts) == 671
        clock = np.r_[alerts, choose(rd, d.seconds.to_numpy(), eligible & multi & hidden)]
        top = tops[clock]
        np.testing.assert_array_equal(clock, r[top])
        j = j + 5
        pair = np.c_[i[top], j[top]]
        diffuse = options["matched"][top] < 0.5
        ix = np.arange(len(clock))
        raw = ix < len(alerts)

        def incident(left, right, r=r, i=i, j=j, clock=clock):
            result = np.zeros((len(d), 10))
            np.add.at(result, (r, i), left)
            np.add.at(result, (r, j), right)
            return result[clock]

        def in_pair(score, pair=pair, ix=ix):
            return pair[ix, score[ix[:, None], pair].argmax(1)]

        def shooter(side, top=top, pair=pair):
            return np.where(side[top] >= 0.5, pair[:, 0], pair[:, 1])

        q = options["matched"]
        share = incident(q, q)
        np.testing.assert_allclose(share.sum(1), 2)
        broken = np.c_[share[:, :5].argmax(1), share[:, 5:].argmax(1) + 5]
        key = 25 * r + 5 * i + j - 5
        target = 25 * clock + 5 * broken[:, 0] + broken[:, 1] - 5
        alt = np.searchsorted(key, target)
        np.testing.assert_array_equal(key[alt], target)
        backward = incident(options["backward"], options["backward"])
        complement = np.log1p(-p.clip(max=1 - 1e-15))
        union = -np.expm1(incident(complement, complement))
        actor = incident(q * direction, q * (1 - direction))
        np.testing.assert_allclose(actor.sum(1), 1)
        player = share.argmax(1)
        slots = np.arange(10)
        peer = np.where(
            (slots // 5 == player[:, None] // 5) & (share > 0), (slots - player[:, None] - 1) % 5, 6
        ).argmin(1)
        policies = dict(
            pair_ready=shooter(direction),
            pair_peer_ready=shooter(swapped),
            pair_receiver=shooter(1 - direction),
            pair_share=in_pair(share),
            all_share=player,
            all_union=union.argmax(1),
            all_actor=actor.argmax(1),
            independent_ready=shooter(direction, alt, broken),
            backward_share=backward.argmax(1),
            other_ally=peer,
        )
        assert all((share[ix, v] > 0).all() for v in policies.values())
        np.savez_compressed(
            OUT / f"gapallocplayer-{split}-local.npz",
            r=clock[raw],
            i=pair[raw, 0],
            j=pair[raw, 1],
            diffuse=diffuse[raw],
            share=share[raw],
            union=union[raw],
            **{k: v[raw] for k, v in policies.items()},
        )

        t = gun[clock, :, :, 0]
        t = np.where((t > 0) & (t <= 192), t, 193)
        first = t.min((1, 2))
        outgoing = t.min(2)
        incoming = t.min(1)
        both = np.minimum(outgoing, incoming)
        original = both[ix, policies["pair_ready"]] <= 192
        late = (first >= 64) & (first <= 192)
        subsets = dict(
            all=raw,
            diffuse=raw & diffuse,
            dominant=raw & ~diffuse,
            late=raw & late,
            multi_hidden=raw & multi[clock] & hidden[clock],
            multi_hidden_late=raw & multi[clock] & hidden[clock] & late,
            first_hidden=~raw,
            first_hidden_late=~raw & late,
        )
        for scope, mask in subsets.items():
            take = ix[mask]
            for model, pick in policies.items():
                slot = pick[mask]
                lag = both[take, slot]
                hit = lag <= 192
                now = hit & (lag == first[mask])
                attacker = now & (outgoing[take, slot] == lag)
                victim = now & (incoming[take, slot] == lag)
                assert np.array_equal(now, attacker | victim)
                pred = union[take, slot]
                bins = np.minimum((pred * 10).astype(int), 9)
                ece = abs(np.bincount(bins, pred - hit)).sum() / len(take)
                by = np.bincount(series[clock[mask]], hit.astype(int) - original[mask], minlength=groups)
                lo, hi = np.quantile(boot @ by, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        calls=len(take),
                        hits=hit.sum(),
                        false_alarms=(~hit).sum(),
                        wrong_player=(~hit & (first[mask] <= 192)).sum(),
                        no_fight=(first[mask] > 192).sum(),
                        first=now.sum(),
                        first_actor=attacker.sum(),
                        first_receiver=victim.sum(),
                        tied_roles=(attacker & victim).sum(),
                        timely=((lag >= 64) & hit).sum(),
                        first_timely=((lag >= 64) & now).sum(),
                        lead_s=np.median(lag[hit]) / 64,
                        precision=hit.mean(),
                        union_forecast=pred.mean(),
                        brier=((pred - hit) ** 2).mean(),
                        ece=ece,
                        outside_top=(slot[:, None] != pair[mask]).all(1).sum(),
                        changed=(slot != policies["pair_ready"][mask]).sum(),
                        gain=by.sum(),
                        low=lo,
                        high=hi,
                    )
                )
        # Illustrate the first chronological out-of-pair choice, without
        # selecting by success. Round-local slots are zero-based in cache.
        outside = np.flatnonzero(raw & (player[:, None] != pair).all(1))
        if len(outside):
            q = outside[0]
            s = player[q]
            print(split, d.iloc[clock[q]].to_dict(), pair[q], s, share[q, s], outgoing[q, s], incoming[q, s])
    table = pd.DataFrame(rows)
    assert (table.wrong_player + table.no_fight == table.false_alarms).all()
    table.to_csv(OUT / "gapallocplayer.csv", index=False)
    print(table.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()

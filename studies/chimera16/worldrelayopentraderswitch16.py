"""Predict a new damage pair with at least 250 ms lead from the one-second update."""

import numpy as np
import pandas as pd
from worldrelayopentraderactor16 import participants
from worldrelayopentraderclock16 import OUT, choice, collapse, data, degrees


def sample(*, competing=False):
    d, z, _, _, t, u, w = data(0, details=True)
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.kill_row)
        assert (idx >= 0).all() and np.array_equal(t, f["tick"][idx])
        h = np.flatnonzero(f["offsets"] == 64).item()
        current = f["x"][idx, h]
        previous = f["x"][idx, np.flatnonzero(f["offsets"] == 32).item()]
        hp = current[:, :, 5]
        keep = (f["remaining"][idx] > 64) & (f["present"][idx, h] | (hp <= 0)).all(1)
    d = d.iloc[keep]
    z, t, u, w, hp = [a[keep] for a in (z, t, u, w, hp)]
    n = len(d)
    history = np.zeros((n, 10, 10))

    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    label = np.zeros_like(u, bool)
    early = np.zeros_like(u, float)
    immediate = np.zeros_like(early)
    repeat = np.zeros(n, bool)
    lag = np.zeros(n, int)
    for j, (key, tick) in enumerate(zip(d.kill_row, t)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, stamp, src, dst, gun, kind, damage = e[lo:hi].T
        ok = (
            (stamp > tick)
            & (stamp <= tick + 192)
            & (gun == 1)
            & (kind == 0)
            & (damage > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
        )
        if not ok.any():
            continue
        prior = ok & (stamp <= tick + 64)
        if prior.any():
            at = prior
            np.maximum.at(history[j], (src[at], dst[at]), (stamp[at] - tick) / 64)
            m = np.isin(10 * u[j] + w[j], src[at] * 10 + dst[at])
            assert m.any()
            early[j] = m / m.sum()
        late = ok & ~prior
        if not late.any():
            continue
        when = stamp[late].min()
        lag[j] = when - tick
        at = late & (stamp == when)
        ids = np.unique(src[at] * 10 + dst[at])
        if competing and lag[j] < 80:
            mask = np.isin(10 * u[j] + w[j], ids)
            assert mask.sum() == len(ids)
            immediate[j] = mask / mask.sum()
        if len(ids) == 1:
            label[j] = 10 * u[j] + w[j] == ids.item()
            assert label[j].sum() == 1
            a, b = divmod(ids.item(), 10)
            repeat[j] = np.any(prior & (((src == a) & (dst == b)) | ((src == b) & (dst == a))))
    eligible = early.any(1)
    d = d.iloc[eligible]
    current, previous = [a[keep][eligible] for a in (current, previous)]
    label, lag, repeat, history, u, w, z, hp = [a[eligible] for a in (label, lag, repeat, history, u, w, z, hp)]
    n = len(d)
    row = np.arange(n)
    r = row[:, None]
    live = hp > 0
    assert (live[r, u] & live[r, w])[label].all()
    label &= (~repeat & (lag >= 80))[:, None]
    result = d, label, lag, history, u, w, z, live, current, previous
    if competing:
        return (*result, immediate[eligible], repeat)
    return result


def main():
    d, label, lag, history, u, w, z, live, current, previous = sample()
    n = len(d)
    row = np.arange(n)
    r = row[:, None]
    outcome = label.any(1)
    print(n, outcome.sum())
    actual = participants(collapse(label)) > 0
    truth = np.c_[collapse(label), ~outcome]

    def both(a):
        return np.dstack([a, np.roll(a, 20, axis=1)])

    sent = history.max(2)
    taken = history.max(1)
    seen = (history[r, u, w] + history[r, w, u]) > 0
    base = np.dstack([z, seen, both(np.dstack([~live[r, u], sent[r, u], taken[r, u]]))])
    valid = live[r, u] & live[r, w]
    dist = np.linalg.norm(current[r, u, :3] - current[r, w, :3], axis=2)

    def aim(x):
        return np.exp(-degrees(x)[r, u, w] / 12)

    now = aim(current)
    frozen = current.copy()
    frozen[:, :, 3:5] = previous[:, :, 3:5]
    turn = now - aim(frozen)
    geo = np.dstack([base, valid * np.exp(-dist / 900), both(now * valid)])
    motion = np.dstack([geo, both(turn * valid), both(np.maximum(turn, 0) * valid)])
    assert np.isfinite(motion).all()
    draws = np.random.default_rng(16)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        boots = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        for model, x in dict(history=base, geometry=geo, turn=motion).items():
            p = choice(x, label, masks)[:, :40]
            pairs = collapse(p)
            players = participants(pairs)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            brier = (risk - outcome) ** 2
            if model == "history":
                ref = loss
            boot = np.bincount(s, loss - ref)[boots].sum(1) / np.bincount(s)[boots].sum(1)
            for policy, score in dict(pressure=risk, participant=players.max(1), duel=pairs.max(1)).items():
                top = np.argsort(-score)[:100]
                hit = actual[row, players.argmax(1)]
                match = collapse(label)[row, pairs.argmax(1)]

                out.append(
                    dict(
                        split=name,
                        model=model,
                        policy=policy,
                        loss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        event_brier=brier.mean(),
                        expected=risk[top].sum(),
                        events=outcome[top].sum(),
                        pairs=match[top].sum(),
                        expected_pairs=pairs.max(1)[top].sum(),
                        participants=hit[top].sum(),
                        coverage=match[top].sum() / outcome.sum(),
                        median_pair_ms=np.median(lag[top[match[top]]] - 64) * 1000 / 64,
                        identity=-np.log((pairs[outcome] / risk[outcome, None])[collapse(label)[outcome]]).mean(),
                    )
                )
    table = pd.DataFrame(out)
    print(table[table.policy == "duel"].round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderswitch16_scores.csv", index=False)


if __name__ == "__main__":
    main()

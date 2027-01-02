"""Update opening forecasts at +64 with survival and observed firearm damage."""

import numpy as np
import pandas as pd
from worldrelayopentraderactor16 import participants
from worldrelayopentraderclock16 import OUT, choice, collapse, data


def main():
    d, z, _, _, t, u, w = data(0, details=True)
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.kill_row)
        assert (idx >= 0).all() and np.array_equal(t, f["tick"][idx])
        h = np.flatnonzero(f["offsets"] == 64).item()
        hp = f["x"][idx, h, :, 5]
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
        if len(ids) == 1:
            label[j] = 10 * u[j] + w[j] == ids.item()
            assert label[j].sum() == 1
            a, b = divmod(ids.item(), 10)
            repeat[j] = np.any(prior & (((src == a) & (dst == b)) | ((src == b) & (dst == a))))
    actual = participants(collapse(label)) > 0

    gap = early.any(1)
    outcome = label.any(1)
    truth = np.c_[collapse(label), ~outcome]
    print(
        "openings, early, timely, ties after 1s, no hit",
        n,
        gap.sum(),
        outcome.sum(),
        ((lag > 64) & ~outcome).sum(),
        (lag == 0).sum(),
    )
    r = row[:, None]
    live = hp > 0
    assert (live[r, u] & live[r, w])[label].all()
    base = np.dstack([z, ~live[r, u], ~live[r, w], gap[:, None].repeat(40, axis=1)])

    def augment(a):
        sent = a.max(2)
        taken = a.max(1)
        return np.dstack([base, a[r, u, w], a[r, w, u], sent[r, u], sent[r, w], taken[r, u], taken[r, w]])

    perm = np.tile(np.arange(10), (n, 1))
    for i in row:
        for side in (0, 1):
            ids = np.flatnonzero(live[i] & (np.arange(10) // 5 == side))
            perm[i, ids] = np.roll(ids, 1)
    wrong = history[row[:, None, None], perm[:, :, None], perm[:, None, :]]
    changed = gap & outcome & ~repeat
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

        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        for model, x in dict(survival=base, swap=augment(wrong), aligned=augment(history)).items():
            p = choice(x, label, masks)[:, :40]
            pairs = collapse(p)
            players = participants(pairs)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            brier = (risk - outcome) ** 2
            if model == "survival":
                ref = loss
            boot = np.bincount(s, loss - ref)[sample].sum(1) / np.bincount(s)[sample].sum(1)
            for policy, score in dict(pressure=risk, participant=players.max(1), duel=pairs.max(1)).items():
                top = np.argsort(-score)[:100]
                hit = actual[row, players.argmax(1)]
                match = collapse(label)[row, pairs.argmax(1)]
                good = top[hit[top]]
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
                        repeated=repeat[top].sum(),
                        changed=(gap & outcome & ~repeat)[top].sum(),
                        quiet=(~gap & outcome)[top].sum(),
                        correct_repeat=(match & repeat)[top].sum(),
                        correct_changed=(match & gap & ~repeat)[top].sum(),
                        correct_quiet=(match & ~gap)[top].sum(),
                        identity=-np.log((pairs[outcome] / risk[outcome, None])[collapse(label)[outcome]]).mean(),
                        ties=((lag[top] > 64) & ~outcome[top]).sum(),
                        absent=(lag[top] == 0).sum(),
                        players=len(good),
                        pairs=match[top].sum(),
                        changed_pair_total=match[changed].sum(),
                        changed_player_total=hit[changed].sum(),
                        changed_total=changed.sum(),
                        lead250=(match[top] & (lag[top] >= 80)).sum(),
                        median_ms=np.median(lag[good] - 64) * 1000 / 64,
                        coverage=len(good) / outcome.sum(),
                    )
                )
    table = pd.DataFrame(out)
    print(table[table.policy == "duel"].round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderupdate16_scores.csv", index=False)


if __name__ == "__main__":
    main()

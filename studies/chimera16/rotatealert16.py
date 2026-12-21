"""One spectator call per round predicting approach at the +2s endpoint.

Only defenders who moved <60 units over the last second and are closer to
the other site qualify. Candidate count uses cutoff information only.
Timings are sampled round seconds, not first movement or reaction times.
Cue ablations retain squad totals. Gun exposure uses a proximity weight,
not actual audibility. Targets use carrier location known to a spectator.
Gun cutoff is summed exp(-distance/800) over active live T shooters >=.2.
Motion-at-alert reranks eligible defenders when assigned cues trigger.
The matched Brier comparisons hold call time and chosen identity fixed.
Series intervals resample all eligible series jointly across both policies.
Examples printed locally are deterministic illustrations, not estimates.
"""

import numpy as np
import pandas as pd
from rotateroute16 import OUT, cues, development


def audit(d, h, split, rows):
    data = dict(np.load(OUT / f"rotateroute-{split}-local.npz"))
    use = data["start"] & data["far"]
    z = {k: v[use] for k, v in data.items()}
    r, j, y = z["r"], z["j"], z["y"]
    team = d.iloc[r]
    rnd = pd.factorize(pd.MultiIndex.from_frame(team[["series", "demo", "round"]]))[0]
    seconds = team.seconds.to_numpy()
    choices = np.bincount(r)[r]
    can_win = np.zeros(len(d), bool)
    np.logical_or.at(can_win, r, y)
    possible = np.unique(rnd[y]).size
    rounds = np.unique(rnd).size
    stride = np.linalg.norm(np.diff(h[r, -5:, j, :3], axis=1), axis=2)
    still = stride[:, :2].sum(1) < 60
    assert (stride[:, 2:].sum(1) < 60).all()
    unique, i = np.unique(r, return_inverse=True)
    i = i.ravel()
    pos = h[unique, -1, :, :3]
    live = h[unique, -1, :, 5] > 0
    near = np.exp(-np.linalg.norm(pos[:, 5:, None] - pos[:, None, :5], axis=3) / 800) * live[:, None, :5]
    grid = np.load(OUT / "radargrid-local.npz")["dist"][unique, ..., 0]
    ix = np.arange(len(unique))
    target = z["target"][np.searchsorted(r, unique)]
    route = grid[ix[:, None], np.c_[target, 1 - target]]
    (now, _), (prior, _) = cues(h, unique, live, route, near)
    a, b = now[i, j - 5], prior[i, j - 5]

    # Site-aligned remote discharge vs the same geometry without a current shot.
    # Shooters must be alive now. Distances reference cutoff positions even for lag.
    recent = np.load(OUT / "fireclock-local.npz")["counts"][unique, :, :5]
    remote = (near[i, j - 5] > 0) & (near[i, j - 5] < np.exp(-1600 / 800))
    at_site = remote & (route[i, 0, -1, :5] <= 800)
    firing = recent[i, -2:].sum(1) > 0
    prior_fire = recent[i, :2].sum(1) > 0
    active = (at_site & firing).any(1)
    lagged = (at_site & prior_fire).any(1)
    strata = dict(
        remote_site_shot=active,
        remote_site_silent=at_site.any(1) & ~active,
        remote_site_new=active & ~lagged,
        remote_site_previous=~active & lagged,
        remote_other_shot=(remote & firing).any(1) & ~active,
        remote_site_only=active & (a[:, 0] == 0) & (a[:, 4] == 0) & (a[:, 6] == 0),
    )

    def first(key, cut):
        order = np.lexsort((j, -z[key], seconds, rnd))
        good = order[z[key][order] >= cut]
        chosen = good[np.unique(rnd[good], return_index=True)[1]]
        assert len(chosen) == len(np.unique(rnd[chosen]))
        return chosen

    series = pd.factorize(team.series)[0]
    count = series.max() + 1
    boot = np.random.default_rng(16).multinomial(count, np.ones(count) / count, 5000)

    def precision_boot(x):
        denom = boot @ np.bincount(series[x], minlength=count)
        num = boot @ np.bincount(series[x], weights=y[x], minlength=count)
        return np.divide(num, denom, out=np.full(len(boot), np.nan), where=denom > 0)

    def report(key, cut, name, x):
        if not x.size:
            return
        obs = y[x]
        p = z[key][x]
        other = can_win[r[x]] & ~obs
        row = dict(
            split=split,
            policy=key,
            cut=cut,
            scope=name,
            eligible_rounds=rounds,
            possible_rounds=possible,
            calls=len(x),
            hits=obs.sum(),
            false=(~obs).sum(),
            other_only=other.sum(),
            neither=(~obs & ~other).sum(),
            series=team.series.iloc[x].nunique(),
            mean_seconds=seconds[x].mean(),
            coverage=len(x) / rounds,
            recall=obs.sum() / possible,
            precision=obs.mean(),
            forecast=p.mean(),
            gap=p.mean() - obs.mean(),
            brier=((obs - p) ** 2).mean(),
        )
        for ref in ["move", "squad", "wrong", "lag", "no_fire", "no_enemy_fire", "no_steps", "no_sight"]:
            row["gain_vs_" + ref] = ((obs - z[ref][x]) ** 2).mean() - row["brier"]
        if name == "all":
            draw = precision_boot(x)
            row["prec_low"], row["prec_high"] = np.nanquantile(draw, [0.025, 0.975])
            row["delta_low"], row["delta_high"] = np.nanquantile(
                draw - precision_boot(first("move", cut)), [0.025, 0.975]
            )
        rows.append(row)

    for key in ["move", "squad", "actual", "wrong", "lag", "no_steps", "no_enemy_fire"]:
        for cut in [0, 0.05, 0.10, 0.15]:
            x = first(key, cut)
            report(key, cut, "all", x)
            if key not in ["actual", "move"]:
                continue
            for name, flag in dict(
                **strata,
                single=choices == 1,
                multiple=choices > 1,
                still_both=still,
                recent_stop=~still,
                step=a[:, 0] > 0,
                no_step=a[:, 0] == 0,
                gun=a[:, 2] >= 0.2,
                no_gun=a[:, 2] < 0.2,
                distant_only=(a[:, 2] > 0) & (a[:, 2] < 0.2),
                no_live_enemy_fire=a[:, 2] == 0,
                own_fire=a[:, 6] > 0,
                new_step=(a[:, 0] > 0) & (b[:, 0] == 0),
                new_gun=(a[:, 2] >= 0.2) & (b[:, 2] < 0.2),
            ).items():
                report(key, cut, name, x[flag[x]])
            if key == "actual":
                order = np.lexsort((j, -z["move"], r))
                best = order[np.unique(r[order], return_index=True)[1]]
                rerank = best[i[x]]
                assert np.array_equal(r[rerank], r[x])
                report("move", cut, "motion_at_alert", rerank)
                report("actual", cut, "changed_at_alert", x[x != rerank])
                report("move", cut, "changed_at_alert", rerank[x != rerank])
                motion = first("move", cut)
                links = np.full(rounds, -1, int)
                links[rnd[motion]] = motion
                align = links[rnd[x]]
                report("actual", cut, "added", x[align < 0])
                report("move", cut, "lost", motion[~np.isin(rnd[motion], rnd[x])])
                for name, flag in dict(
                    earlier=seconds[x] < seconds[align],
                    later=seconds[x] > seconds[align],
                    same=seconds[x] == seconds[align],
                ).items():
                    m = flag & (align >= 0)
                    report("actual", cut, name, x[m])
                    report("move", cut, name, align[m])
            if key == "actual" and cut == 0.10 and split == "extra":
                from rotatecall16 import anchors, future

                ar = anchors(h)
                after = future(d, h, ar)
                for hit in (True, False):
                    candidates = x[(y[x] == hit) & (z[key][x] - z["squad"][x] >= 0.005)]
                    if not candidates.size:
                        continue
                    q = candidates[0]
                    end = after[np.searchsorted(ar, r[q]), j[q] - 5]
                    print(
                        dict(
                            hit=hit,
                            map=team["map"].iloc[q],
                            seconds=seconds[q],
                            slot=j[q],
                            choices=choices[q],
                            stride=stride[q],
                            move=z["move"][q],
                            squad=z["squad"][q],
                            actual=z[key][q],
                            cues=a[q],
                            prior=b[q],
                            another=bool(can_win[r[q]] and not y[q]),
                            displacement=np.linalg.norm(end[:3] - h[r[q], -1, j[q], :3]) if end[3] > 0 else None,
                        )
                    )
    # Separately trigger on geography + discharge without a minimum model score.
    # These retrospective strata can overlap across rounds.
    order = np.lexsort((j, -z["move"], seconds, rnd))
    for name, flag in strata.items():
        good = order[flag[order]]
        x = good[np.unique(rnd[good], return_index=True)[1]]
        report("actual", 0, "rule_" + name, x)
    # First exposure to the geometry alone, before inspecting shot history.
    # Compare the same slow-far eligibility and avoid waiting for a late shot.
    eligible = order[at_site.any(1)[order]]
    first_site = eligible[np.unique(rnd[eligible], return_index=True)[1]]
    ally = (np.arange(5, 10)[None, :] != j[:, None]) & live[i, 5:] & (route[i, 0, -1, 5:] <= 800)
    ally_shot = (ally & (now[i, :, 6] > 0)).any(1)

    def site_condition(flag):
        return first_site[flag[first_site]]

    shot_draw = precision_boot(site_condition(active))
    silent_draw = precision_boot(site_condition(~active))
    for name, flag in dict(
        shot=active,
        silent=~active,
        new=active & ~lagged,
        prior_only=~active & lagged,
        neither=~active & ~lagged,
        both=active & lagged,
    ).items():
        selected = site_condition(flag)
        report("actual", 0, "site_first_" + name, selected)
        if selected.size and name == "shot":
            rows[-1]["site_diff_low"], rows[-1]["site_diff_high"] = np.nanquantile(
                shot_draw - silent_draw, [0.025, 0.975]
            )
        if name in ["shot", "silent"]:
            for ctx, mask in dict(
                ally=ally_shot,
                quiet_ally=~ally_shot,
                one_t=at_site.sum(1) == 1,
                quiet_here=(a[:, 0] == 0) & (a[:, 4] == 0) & (a[:, 6] == 0),
                still=still,
            ).items():
                report("actual", 0, "site_first_" + name + "_" + ctx, site_condition(flag & mask))
    # Fixed rounds, first eligible anchor and identical candidate set. No score-based skipping.
    ma, mb = first("actual", 0), first("move", 0)
    assert np.array_equal(r[ma], r[mb])
    report("actual", 0, "changed_pick", ma[ma != mb])
    report("move", 0, "changed_pick", mb[ma != mb])


if __name__ == "__main__":
    d, h, _, _ = development()
    rows = []
    for split in ["teams", "maps", "extra"]:
        audit(d, h, split, rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotatealert.csv", index=False)
    print(
        out.query("scope=='all' and policy in ['actual','move']")[
            ["split", "policy", "cut", "calls", "hits", "other_only", "precision", "forecast", "gain_vs_move"]
        ]
        .round(5)
        .to_string(index=False)
    )

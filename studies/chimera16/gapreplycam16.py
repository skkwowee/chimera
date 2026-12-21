"""Forecast second-kill spectator POV at the fixed 40% gapreplycal clock.

Sum over hypothetical directed opening kills and all four continuation
roles. Within each role, distribute mass over legal surviving pairs by
their cutoff forecasts. These fixed allocations do not model any actual
post-opener state. All forecasts precede both kills. Keep no-follow calls
in the denominator. No observed opener chooses a POV or enters the cache.
The forecast and Brier columns always score the remaining-matchups
involvement estimate for the selected slot, regardless of ranking rule.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapreplychain16 import labels
from history16 import OUT, development


def allocate(first, chain, mask, weights):
    """Return joint second-killer and second-victim mass in absolute slots."""
    n = len(first)
    window, u, v = np.where(first > 0)
    role = first[window, u, v, None] * chain[window, u, v]
    own = (u // 5 * 5)[:, None] + np.arange(5)
    rival = (v // 5 * 5)[:, None] + np.arange(5)
    allowed = mask[window[:, None, None], own[:, :, None], rival[:, None, :]]
    allowed &= rival[:, None, :] != v[:, None, None]
    result = np.zeros_like(first)
    for c in (1, 2, 3, 4):
        # A double or trade includes u. Ally and other fights exclude u.
        select = allowed & ((own[:, :, None] == u[:, None, None]) == (c in (1, 3)))
        source, i, j = np.where(select)
        a, b = own[source, i], rival[source, j]
        if c in (3, 4):
            a, b = b, a
        r = window[source]
        w = weights[r, a, b]
        norm = np.bincount(source, w, minlength=len(u))
        assert np.all(norm[role[:, c] > 0] > 0)
        np.add.at(result, (r, a, b), w * role[source, c] / norm[source])
    target = np.bincount(window, role[:, 1:].sum(1), minlength=n)
    np.testing.assert_allclose(result.sum((1, 2)), target)
    return result


def forecast(split, d):
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(OUT / f"gapreplymix-{split}-local.npz") as mix:
        prob = mix["full"][:, 1:].reshape(-1, 2, 5).sum(1)[:, 1:].sum(1)
        pool = mix["r"]
        chosen = choose(rd[pool], d.seconds.to_numpy()[pool], prob >= 0.4)
        row, score = pool[chosen], prob[chosen]
    size = len(row)
    assert size == dict(teams=305, maps=306, extra=403)[split]
    lookup = np.full(len(d), -1)
    lookup[row] = np.arange(size)
    first = np.zeros((size, 10, 10))
    chain = np.zeros((size, 10, 10, 5))
    raw, backward, ready = [np.zeros_like(first) for _ in range(3)]
    lanes = "gapallocx-extra" if split == "extra" else f"gaplanes-{split}"
    side = "gapallocready-extra" if split == "extra" else f"gapreadyfirst-{split}"
    with (
        np.load(OUT / f"gapopener-{split}-local.npz") as opening,
        np.load(OUT / f"gapreplychain-{split}-local.npz") as response,
        np.load(OUT / f"{lanes}-local.npz") as risk,
        np.load(OUT / f"{side}-local.npz") as direction,
    ):
        for k in ("r", "i", "j"):
            for data in (response, risk, direction):
                np.testing.assert_array_equal(opening[k], data[k])
        use = lookup[opening["r"]] >= 0
        r, i, j = lookup[opening["r"][use]], opening["i"][use], opening["j"][use]
        first[r, i, j], first[r, j, i] = opening["first"][use].T
        chain[r, i, j], chain[r, j, i] = response["full"][use].transpose(1, 0, 2)
        raw[r, i, j] = raw[r, j, i] = risk["forward"][use]
        backward[r, i, j] = backward[r, j, i] = risk["reverse"][use]
        p = direction["history"][use]
        ready[r, i, j], ready[r, j, i] = raw[r, i, j] * p, raw[r, i, j] * (1 - p)
    mask = first > 0
    np.testing.assert_array_equal(raw > 0, mask)
    share = raw.sum(2)
    a, b = divmod(raw.reshape(size, -1).argmax(1), 10)
    assert (a < 5).all() and (b >= 5).all()
    ix = np.arange(size)
    policies = dict(
        raw_share=share.argmax(1),
        primary=np.where(share[ix, a] >= share[ix, b], a, b),
        opener=first.sum(2).argmax(1),
        opener_pair=(first.sum(1) + first.sum(2)).argmax(1),
    )
    for name, weight in dict(uniform=mask.astype(float), backward=backward, raw=raw, ready=ready).items():
        joint = allocate(first, chain, mask, weight)
        np.testing.assert_allclose(joint.sum((1, 2)), score)
        policies[name] = (joint.sum(1) + joint.sum(2)).argmax(1)
        policies[name + "_killer"] = joint.sum(2).argmax(1)
    # The remaining variant reuses directed opener scores as relative
    # weights for the surviving players' hypothetical second matchups.
    joint = allocate(first, chain, mask, first)
    np.testing.assert_allclose(joint.sum((1, 2)), score)
    killer, victim = joint.sum(2), joint.sum(1)
    involvement = killer + victim
    policies["remaining"] = involvement.argmax(1)
    policies.update(follow_killer=killer.argmax(1), follow_victim=victim.argmax(1))
    assert all((share[ix, pick] > 0).all() for pick in policies.values())
    np.savez_compressed(
        OUT / f"gapreplycam-{split}-local.npz",
        r=row,
        score=score,
        killer=killer,
        victim=victim,
        involvement=involvement,
        **policies,
    )
    return row, policies, involvement


def main():
    d, h, _, _ = development()
    forecasts = {split: forecast(split, d) for split in ("teams", "maps", "extra")}
    # Evaluation begins after all camera choices have been saved.
    _, _, reply = labels(h)
    with np.load(OUT / "outcomes-local.npz") as data:
        delay, who = data["when"], data["who"]
    when = np.where(delay > 0, delay, 999)
    results = []
    for split, (row, policies, involvement) in forecasts.items():
        c = reply[row]
        event = c > 0
        assert event.sum() == dict(maps=166, teams=165, extra=218)[split]
        i, j = when[row].argsort(1)[:, :2].T
        initial, second = when[row, i], when[row, j]
        shooter = who[row, j]
        assert (shooter[event] != j[event]).all()
        group = pd.factorize(d.series.iloc[row])[0]
        m = group.max() + 1
        draws = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)

        def success(slot, event=event, shooter=shooter, j=j):
            return event & ((slot == j) | (slot == shooter))

        for name, slot in policies.items():
            hit = success(slot)
            pred = involvement[np.arange(len(row)), slot]
            rec = dict(
                split=split,
                model=name,
                calls=len(row),
                events=event.sum(),
                hits=hit.sum(),
                killer=(event & (slot == shooter)).sum(),
                victim=(event & (slot == j)).sum(),
                false_alarms=(~hit).sum(),
                no_follow=(~event).sum(),
                wrong_player=(event & ~hit).sum(),
                precision=hit.mean(),
                conditional=hit.sum() / event.sum(),
                lead_s=np.median(second[hit]) / 64,
                initial_s=np.median(initial[hit]) / 64,
                timely_first=(hit & (initial >= 64)).sum(),
                timely_second=(hit & (second >= 64)).sum(),
                switched=(slot != policies["primary"]).sum(),
                forecast=pred.mean(),
                brier=np.mean((pred - hit) ** 2),
            )
            for t, key in enumerate(("double", "ally", "trade", "other"), start=1):
                rec[key + "_events"] = (c == t).sum()
                rec[key + "_hits"] = (hit & (c == t)).sum()
            for ctrl in ("primary", "raw_share", "uniform", "uniform_killer", "backward_killer"):
                diff = hit.astype(int) - success(policies[ctrl])
                total = np.bincount(group, diff)
                lower, upper = np.quantile(draws @ total, [0.025, 0.975])
                rec.update({ctrl + "_gain": diff.sum(), ctrl + "_low": lower, ctrl + "_high": upper})
            results.append(rec)
    table = pd.DataFrame(results)
    table.to_csv(OUT / "gapreplycam.csv", index=False)
    print(table.iloc[:, :18].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

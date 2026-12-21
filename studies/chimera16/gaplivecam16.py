"""Spectator POV at a confirmed opening death, development only.

Condition on a unique opposing kill within three seconds of the sampled
snapshot. The next death must be a strict opposing kill within 128 ticks.
All eligible opening deaths are evaluated, including round endings.
The survivors scope removes forced abstentions. Thresholds on the exchange
score apply to every rule for comparison at identical post-kill clocks.
Before ranks use only earlier snapshot forecasts, scaled by the probability
of any valid opener to compare calibration in this conditional cohort.

At the opening tick, replace the uncertain opener by its observed identity.
Keep the initial matchup scores. For an already damaged surviving pair,
test fixed likelihood multipliers on either continuation direction versus
all other outcomes including no reply. Only the first recorded firearm hit
per direction is available. This cannot recover current health, shots that
missed or actual perception. No later event selects a player or threshold.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapreplycam16 import allocate
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def forecast(split, row, opener, victim, start, size):
    lookup = np.full(size, -1)
    lookup[row] = np.arange(len(row))
    prior = np.zeros((len(row), 10, 10))
    chain = np.zeros((*prior.shape, 5))
    with (
        np.load(OUT / f"gapopener-{split}-local.npz") as first,
        np.load(OUT / f"gapreplychain-{split}-local.npz") as reply,
    ):
        for key in ("r", "i", "j"):
            np.testing.assert_array_equal(first[key], reply[key])
        keep = lookup[first["r"]] >= 0
        r, i, j = lookup[first["r"][keep]], first["i"][keep], first["j"][keep]
        prior[r, i, j], prior[r, j, i] = first["first"][keep].T
        chain[r, i, j], chain[r, j, i] = reply["full"][keep].transpose(1, 0, 2)
    legal = prior > 0
    before = allocate(prior, chain, legal, prior) / prior.sum((1, 2), keepdims=True)
    idx = np.arange(len(row))
    certain = np.zeros_like(prior)
    assert legal[idx, opener, victim].all()
    certain[idx, opener, victim] = 1
    known = allocate(certain, chain, legal, prior)
    np.testing.assert_allclose(known.sum((1, 2)), 1 - chain[idx, opener, victim, 0])
    assert not known[idx, victim].any() and not known[idx, :, victim].any()
    # Force all unobserved or later ticks to zero immediately.
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[row, :, :, 0]
    prefix = np.where((gun > 0) & (gun <= start[:, None, None]), gun, 0)
    exchange = np.maximum(prefix, prefix.swapaxes(1, 2))
    exchange[idx, victim] = 0
    exchange[idx, :, victim] = 0
    ongoing = exchange.any((1, 2))

    def update(mask, factor):
        extra = known * mask * (factor - 1)
        return (known + extra) / (1 + extra.sum((1, 2), keepdims=True))

    # Preserve involvement of each player in any continuing fight, while
    # breaking which specific opponents have damaged one another.
    involved = exchange.any(1)
    prior_hit = (prefix > 0) & (prefix < start[:, None, None])
    fields = dict(
        before=before,
        known=known,
        activity=update(involved[:, :, None] | involved[:, None, :], 4),
        exchange=update(exchange > 0, 4),
        strong=update(exchange > 0, 12),
        strict=update(prior_hit | prior_hit.swapaxes(1, 2), 4),
    )
    scores = {key: x.sum(2) for key, x in fields.items()}
    picks = {key: p.argmax(1) for key, p in scores.items()}
    for key, p in scores.items():
        assert (p >= 0).all() and (p.sum(1) <= 1 + 1e-9).all()
        if key != "before":
            # If nobody on the opposing team remains, predict no event.
            picks[key][p.sum(1) == 0] = -1
            assert (p[idx, victim] == 0).all()
    trader = fields["exchange"][idx, :, opener]
    assert np.all(trader.sum(1) <= 1 + 1e-9)
    np.savez_compressed(
        OUT / f"gaplivecam-{split}-local.npz",
        r=row,
        first_tick=start,
        opener=opener,
        victim=victim,
        ongoing=ongoing,
        trader_p=trader,
        **picks,
        **{key + "_p": p for key, p in scores.items()},
    )
    return picks, scores, ongoing, trader


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    output = []
    for split in ("maps", "teams", "extra"):
        pool = (np.arange(len(d)) >= n) == (split == "extra")
        row = np.flatnonzero(pool & (t["killer"] >= 0))
        start = t["first_tick"][row]
        picks, scores, ongoing, trader = forecast(split, row, t["killer"][row], t["victim"][row], start, len(d))
        idx = np.arange(len(row))
        # Evaluation only from here onward.
        shooter, victim = t["second_killer"][row], t["second_victim"][row]
        role = t["reply"][row]
        event = role > 0
        gap = t["second_tick"][row] - start
        assert ((gap[event] > 0) & (gap[event] <= 128)).all()
        truth = np.eye(11)[shooter + 1]
        group = pd.factorize(d.series.iloc[row])[0]
        groups = group.max() + 1
        boot = np.random.default_rng(16).multinomial(groups, np.ones(groups) / groups, size=5000)
        change = scores["exchange"].max(1)
        live = change > 0
        assert not event[~live].any()
        clock = d.seconds.to_numpy()[row] + start / 64
        once = choose(rd[row], clock, change >= 0.2)
        likely = trader.max(1) >= 0.2
        for scope, mask in dict(
            all=idx >= 0,
            survivors=live,
            ongoing=ongoing,
            quiet=~ongoing & live,
            score20=change >= 0.2,
            score30=change >= 0.3,
            first20=np.isin(idx, once),
            likely_trade=likely,
        ).items():
            if not mask.any():
                continue
            choices = dict(picks)
            if scope == "likely_trade":
                choices["trader"] = trader.argmax(1)
            for key, pick in choices.items():
                p = scores.get(key, scores["exchange"])
                prob = p.max(1)
                if key == "trader":
                    prob = p[idx, pick]
                hit = mask & event & (pick == shooter)
                receiver = mask & event & (pick == victim)
                wrong = mask & event & ~hit
                lead = gap + (start if key == "before" else 0)
                joint = np.c_[1 - p.sum(1), p]
                bins = np.minimum((prob[mask] * 10).astype(int), 9)
                error = np.bincount(bins, prob[mask] - hit[mask])
                rec = dict(
                    split=split,
                    scope=scope,
                    model=key,
                    windows=mask.sum(),
                    no_candidate=(mask & (pick < 0)).sum(),
                    events=(mask & event).sum(),
                    hits=hit.sum(),
                    receiver=receiver.sum(),
                    false_alarms=(mask & ~hit & (pick >= 0)).sum(),
                    wrong_shooter=wrong.sum(),
                    no_follow=(mask & ~event).sum(),
                    precision=hit.sum() / mask.sum(),
                    forecast=prob[mask].mean(),
                    ece=abs(error).sum() / mask.sum(),
                    brier=np.mean((prob[mask] - hit[mask]) ** 2),
                    joint_brier=np.mean(((joint[mask] - truth[mask]) ** 2).sum(1)),
                    median_lead_s=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                    timely=(hit & (lead >= 64)).sum(),
                    timely_fraction=(hit & (lead >= 64)).sum() / max(1, hit.sum()),
                    timely_after=(hit & (gap >= 64)).sum(),
                    possible_after=(mask & event & (gap >= 64)).sum(),
                    changed=(mask & (pick != picks["known"])).sum(),
                    trade_forecast=trader[idx[mask], pick[mask]].mean() if key == "trader" else None,
                )
                for c, name in enumerate(("double", "ally", "trade", "other"), start=1):
                    rec[name + "_events"] = (mask & (role == c)).sum()
                    rec[name + "_hits"] = (hit & (role == c)).sum()
                for ref in ("before", "known"):
                    delta = hit.astype(int) - (mask & event & (picks[ref] == shooter))
                    by = np.bincount(group, delta)
                    lo, hi = np.quantile(boot @ by, [0.025, 0.975])
                    rec.update({ref + "_gain": delta.sum(), ref + "_low": lo, ref + "_high": hi})
                output.append(rec)
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gaplivecam.csv", index=False)
    print(out.query("scope=='first20' or model=='trader'").iloc[:, :21].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

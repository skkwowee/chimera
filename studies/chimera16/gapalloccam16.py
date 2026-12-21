"""One spectator camera decision per round using development pair scores.

Compare absolute three-second damage probability with the top pair's
share of all pair scores at the same clock. Normalization cannot change
the top pair within a clock. It can change the first qualifying clock.
Fixed policies are chronological. Equal-volume thresholds are retrospective
round peak quantiles using scores only, for diagnostics, not live cutoffs.

Top two means two distinct pair guesses. The camera alternative requires the
same player in both guesses. Adaptive adds that alternate only for diffuse
clocks (top share below half) if its raw score is at least 0.20. Report
both per-call and per-name precision so extra guesses have a visible cost.
Round recall uses rounds with a positive sampled window, never unobserved
parts of rounds. First means a selected pair ties the earliest firearm
damage tick in the window. No score here represents a player's information.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    group = pd.factorize(d.series)[0]
    m = group.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        r, i, j, p, options = pairing(split)
        q = options["matched"]
        count = np.bincount(r)
        assert len(count) == len(d)
        assert (np.diff(25 * r + 5 * i + j) > 0).all()

        def best(mask, p=p, r=r):
            order = np.flatnonzero(mask)
            order = order[np.argsort(-p[order], kind="stable")]
            window, idx = np.unique(r[order], return_index=True)
            take = np.full(len(d), -1)
            take[window] = order[idx]
            return take

        top = best(p > 0)
        assert (top >= 0).all()
        other = np.arange(len(p)) != top[r]
        shared = (i == i[top[r]]) | (j == j[top[r]])
        second = best(other)
        camera = best(other & shared)
        np.testing.assert_array_equal(second >= 0, count > 1)
        np.testing.assert_array_equal(camera >= 0, count > 1)
        raw, share = p[top], q[top]
        rival = np.where(camera >= 0, p[camera], 0)
        adaptive = np.where((share < 0.5) & (rival >= 0.2), camera, -1)
        scores = dict(raw=raw, share=share, product=raw * share, margin=raw - rival)
        times = np.c_[gun[r, i, j + 5, 0], gun[r, j + 5, i, 0]]
        tick = np.where((times > 0) & (times <= 192), times, 193).min(1)
        first = np.full(len(d), 193)
        np.minimum.at(first, r, tick)
        assert (tick <= 192).sum() == 4121
        positive_rounds = np.unique(rd[first <= 192]).size

        def matches(ix, extra=None, top=top, tick=tick):
            a = tick[top[ix]]
            b = np.full_like(a, 193)
            missing = np.ones(len(ix), bool)
            if extra is not None:
                missing = extra[ix] < 0
                b[~missing] = tick[extra[ix[~missing]]]
            return a, b, (~missing).sum()

        def stats(ix, extra=None, first=first, matches=matches):
            a, b, added = matches(ix, extra)
            t = np.minimum(a, b)
            hit = t <= 192
            timely = hit & (t >= 64)
            earliest = hit & (t == first[ix])
            by = np.bincount(group[ix], hit, minlength=m)
            return hit, timely, earliest, t, added, (a <= 192).sum() + (b <= 192).sum(), by

        def cutoff(score, mask, budget):
            peak = np.full(rd.max() + 1, -np.inf)
            np.maximum.at(peak, rd[mask], score[mask])
            ordered = np.sort(peak)[::-1]
            assert np.isfinite(ordered[budget - 1]) and ordered[budget - 1] > ordered[budget]
            return (ordered[budget - 1] + ordered[budget]) / 2

        # Each tuple gives a fixed or matched rule and a chronological
        # single-pair raw reference with the same number of calls.
        raw_ix = choose(rd, sec, raw >= 0.5)
        majority = choose(rd, sec, (raw >= 0.5) & (share >= 0.5))
        all_rows = count >= 1
        majority_ref = choose(rd, sec, raw >= cutoff(raw, all_rows, len(majority)))
        policies = [
            ("fixed", "raw", 0.5, raw_ix, raw_ix),
            ("fixed", "raw_majority", 0.5, majority, majority_ref),
            ("matched_majority", "raw", cutoff(raw, all_rows, len(majority)), majority_ref, majority_ref),
        ]
        multi = count >= 2
        for level in (0.5, 0.7):
            ref = choose(rd, sec, multi & (raw >= level))
            for name, score in scores.items():
                cut = level if name == "raw" else cutoff(score, multi, len(ref))
                pick = choose(rd, sec, multi & (score >= cut))
                policies.append((f"multi_{level}", name, cut, pick, ref))
        for mode, model, cut, primary, ref in policies:
            assert len(primary) == len(ref) == np.unique(rd[primary]).size
            for subset in ["all", "diffuse", "dominant"] if mode == "fixed" and model == "raw" else ["all"]:
                ix = primary
                if subset != "all":
                    ix = ix[(share[ix] < 0.5) == (subset == "diffuse")]
                ref_by = stats(ref if subset == "all" else ix)[-1]
                for variant, extra in dict(one=None, top_two=second, shared=camera, adaptive=adaptive).items():
                    hit, timely, earliest, t, added, correct, by = stats(ix, extra)
                    lo, hi = np.quantile(boot @ (by - ref_by), [0.025, 0.975])
                    if split == "maps" and mode == "fixed" and model == "raw" and subset == "all" and variant == "one":
                        assert (len(ix), hit.sum(), timely.sum()) == (671, 508, 97)
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            score=model,
                            cutoff=cut,
                            subset=subset,
                            variant=variant,
                            calls=len(ix),
                            added=added,
                            coverage=len(ix) / np.unique(rd).size,
                            positives=positive_rounds,
                            hits=hit.sum(),
                            false_calls=(~hit).sum(),
                            precision=hit.mean(),
                            recall=hit.sum() / positive_rounds,
                            name_precision=correct / (len(ix) + added),
                            pair_recall=correct / (tick <= 192).sum(),
                            first=earliest.sum(),
                            timely=timely.sum(),
                            first_timely=(earliest & timely).sum(),
                            lead_s=np.median(t[hit]) / 64,
                            top_p=raw[ix].mean(),
                            share=share[ix].mean(),
                            gain=(by - ref_by).sum(),
                            low=lo,
                            high=hi,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapalloccam.csv", index=False)
    show = out.query("split=='maps' and ((mode=='fixed' and score=='raw') or variant=='one')")
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
